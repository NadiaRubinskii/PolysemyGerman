
import os
import numpy as np
import pandas as pd
import torch
import spacy
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from transformers import BertTokenizerFast, BertModel
from tqdm import tqdm

# ── Configuration ──────────────────────────────────────────────────────────────
SOURCE_CSV             = "sentences_deduplicated.csv"  # path to your source file
MODEL_NAME             = "gbert-base" # path to location of the model
SPACY_MODEL            = "de_core_news_md"
K_MIN                  = 2
K_MAX                  = 15
N_PCA_COMPONENTS       = 50   # global PCA before clustering
MIN_SENTENCES_PER_CLUSTER = 3
BATCH_SIZE             = 16
MAX_LENGTH             = 512

EMBEDDING_CACHE = "embeddings_cache.npy"   # raw 768-D target-word embeddings (no PCA)
SENTENCES_CACHE = "sentences_cache.csv"    # DataFrame aligned with embeddings
RESULTS_CSV     = "abgabeclustering_results.csv" # cluster labels used for JSD/APD/ED

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check_file_exists(path):
    """Raises an error if the output file already exists to prevent accidental overwriting."""
    if os.path.exists(path):
        raise FileExistsError(
            f"{path} already exists — rename or remove it before running this script."
        )


# ── 1. Locate target word in sentence ─────────────────────────────────────────

def find_word_span(doc, keyword):
    """Returns the character start and end position of the target word in the sentence.

    Matches by lemma or surface form to handle inflected variants
    (e.g. 'Fäusten' -> lemma 'Faust'). Returns (None, None) if no match is found.
    """
    keyword_lower = keyword.lower()
    for token in doc:
        if token.lemma_.lower() == keyword_lower or token.text.lower() == keyword_lower:
            return token.idx, token.idx + len(token.text)
    return None, None


# ── 2. Compute target-word embeddings via BERT ────────────────────────────────

def compute_target_embeddings(df, model_name):
    """Pools only the BERT subword tokens of the target word (mean, last layer).

    Falls back to full-sentence mean-pooling if the target word cannot be located.
    """
    print(f"\nLoading BERT model: {model_name}  (device: {device})")
    tokenizer = BertTokenizerFast.from_pretrained(model_name)
    model     = BertModel.from_pretrained(model_name).to(device)
    model.eval()

    print(f"Loading spaCy model ({SPACY_MODEL}) for target-word localisation...")
    nlp = spacy.load(SPACY_MODEL, disable=["parser", "ner"])

    sentences = df["sentence"].tolist()
    keywords  = df["keyword"].tolist()

    print("Tokenising sentences with spaCy (lemma matching)...")
    docs = list(tqdm(nlp.pipe(sentences, batch_size=64), total=len(sentences), desc="spaCy"))

    all_embeddings = []
    fallback_count = 0

    print(f"\nComputing target-word embeddings for {len(sentences)} sentences...")
    with tqdm(total=len(sentences), unit="sent", desc="BERT embeddings") as pbar:
        for i in range(0, len(sentences), BATCH_SIZE):
            batch_sentences = sentences[i:i + BATCH_SIZE]
            batch_keywords  = keywords[i:i + BATCH_SIZE]
            batch_docs      = docs[i:i + BATCH_SIZE]

            encoded = tokenizer(
                batch_sentences,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_offsets_mapping=True,
            )
            offset_mapping = encoded.pop("offset_mapping")
            encoded        = {k: v.to(device) for k, v in encoded.items()}

            with torch.no_grad():
                outputs = model(**encoded)
            token_emb = outputs.last_hidden_state   # (B, L, H)

            for j, (doc, keyword) in enumerate(zip(batch_docs, batch_keywords)):
                char_start, char_end = find_word_span(doc, keyword)

                if char_start is not None:
                    indices = [
                        t for t, (s, e) in enumerate(offset_mapping[j].tolist())
                        if s < char_end and e > char_start and e > s
                    ]
                else:
                    indices = []

                if indices:
                    emb = token_emb[j][indices].mean(0).cpu().numpy()
                else:
                    # Fallback: mean-pool over all non-padding tokens
                    mask = encoded["attention_mask"][j].bool()
                    emb  = token_emb[j][mask].mean(0).cpu().numpy()
                    fallback_count += 1

                all_embeddings.append(emb)
            pbar.update(len(batch_sentences))

    fallback_rate = fallback_count / len(sentences)
    print(
        f"Done. Fallback to sentence embedding: {fallback_count} / {len(sentences)} "
        f"({fallback_rate:.1%}) — target word not found in sentence."
    )
    return np.array(all_embeddings)


# ── 3. Dimensionality reduction ───────────────────────────────────────────────

def reduce_dimensions(embeddings, n_components):
    """Applies global PCA to reduce the curse of dimensionality for small keyword groups."""
    n_comp = min(n_components, embeddings.shape[0] - 1, embeddings.shape[1])
    print(f"\nPCA: {embeddings.shape[1]}D -> {n_comp}D ...")
    pca     = PCA(n_components=n_comp, random_state=27)
    reduced = pca.fit_transform(embeddings)
    print(f"Explained variance: {pca.explained_variance_ratio_.sum():.1%}")
    return reduced


# ── 4. Elbow method (inertia-based) ──────────────────────────────────────────

def elbow_best_k(embeddings, k_min, k_max):
    """Selects the optimal number of clusters k via the second derivative of inertia."""
    n          = len(embeddings)
    k_max_eff  = min(k_max, n - 1)

    if k_max_eff < k_min:
        return k_min

    k_values = list(range(k_min, k_max_eff + 1))
    inertias = [
        KMeans(n_clusters=k, random_state=27, n_init=10).fit(embeddings).inertia_
        for k in k_values
    ]

    if len(inertias) < 3:
        return k_values[0]

    second_derivative = np.diff(np.diff(inertias))
    best_idx          = np.argmax(second_derivative) + 1
    return k_values[best_idx]


# ── 5. K-Means per keyword, jointly across all time windows ───────────────────

def kmeans_per_keyword(df, embeddings, k_min=K_MIN, k_max=K_MAX):
    """Fits ONE K-Means model per keyword across all time windows, then predicts per window.

    This ensures cluster labels are comparable across time windows. Independent
    fitting per (keyword, time window) would produce non-comparable labels.
    """
    embeddings_norm = normalize(embeddings, norm="l2")

    df = df.copy()
    df["cluster_label"]   = -1
    df["n_clusters"] = -1

    keywords = sorted(df["keyword"].unique())

    for keyword in tqdm(keywords, desc="K-Means per keyword"):
        mask_kw  = df["keyword"] == keyword
        idx_all  = df[mask_kw].index
        emb_all  = embeddings_norm[idx_all]
        n        = len(emb_all)

        # Dynamically cap k_max so each cluster has at least MIN_SENTENCES_PER_CLUSTER
        k_max_eff = min(k_max, n // MIN_SENTENCES_PER_CLUSTER)
        if k_max_eff < k_min:
            tqdm.write(f"  [SKIP] {keyword}: {n} sentences (< {k_min * MIN_SENTENCES_PER_CLUSTER} minimum)")
            continue

        k      = elbow_best_k(emb_all, k_min=k_min, k_max=k_max_eff)
        kmeans = KMeans(n_clusters=k, random_state=27, n_init=10).fit(emb_all)
        tqdm.write(f"  [OK] {keyword}: {n} sentences -> k={k} (inertia={kmeans.inertia_:.2f})")

        for time_window in sorted(df[mask_kw]["decade"].unique()):
            mask   = mask_kw & (df["decade"] == time_window)
            idx    = df[mask].index
            emb    = embeddings_norm[idx]
            labels = kmeans.predict(emb)   # same model for all windows -> comparable labels

            df.loc[idx, "cluster_label"]   = labels
            df.loc[idx, "n_clusters"] = k

    return df


# ── 6. Save results ───────────────────────────────────────────────────────────

def save_results(df, path):
    """Writes only clustered rows (cluster_label >= 0) to CSV."""
    results = (
        df[df["cluster_label"] >= 0]
        [["keyword", "decade", "year", "sentence", "cluster_label", "n_clusters"]]
        .sort_values(["keyword", "decade", "cluster_label"])
        .reset_index(drop=True)
    )
    results.to_csv(path, index=False, encoding="utf-8", sep=";")

    skipped = (df["cluster_label"] == -1).sum()
    print(f"\nSaved: {path}  ({len(results)} rows)")
    print(f"Skipped (too few sentences): {skipped}")
    print("Unique k values per keyword (should be 1 per keyword):")
    print(results.groupby("keyword")["n_clusters"].nunique().value_counts().to_string())
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    for path in (EMBEDDING_CACHE, SENTENCES_CACHE, RESULTS_CSV):
        check_file_exists(path)

    print("Loading sentence table...")
    df = pd.read_csv(SOURCE_CSV, sep=";", encoding="utf-8")
    df.columns = [c.strip() for c in df.columns]
    n_dupes = df.duplicated(subset=["keyword", "decade", "sentence"]).sum()
    note    = f" (Warning: {n_dupes} duplicate keyword+decade+sentence rows, NOT removed)" if n_dupes else ""
    print(f"  {len(df)} sentences, {df['keyword'].nunique()} keywords{note}")

    embeddings = compute_target_embeddings(df, MODEL_NAME)
    np.save(EMBEDDING_CACHE, embeddings)
    df.to_csv(SENTENCES_CACHE, sep=";", index=False, encoding="utf-8")
    print(f"Cache saved: {EMBEDDING_CACHE}  ({embeddings.nbytes // 1_000_000} MB)")

    embeddings_pca = reduce_dimensions(embeddings, N_PCA_COMPONENTS)

    print("\nK-Means (shared cluster space per keyword, across all time windows)...")
    df_clustered = kmeans_per_keyword(df, embeddings_pca)
    results      = save_results(df_clustered, RESULTS_CSV)

    print("\nDone. Preview:")
    print(results.head(10).to_string())