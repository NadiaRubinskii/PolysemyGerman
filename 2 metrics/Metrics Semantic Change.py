import pandas as pd
import numpy as np
from scipy.spatial.distance import jensenshannon, cdist
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# ── Configuration ──────────────────────────────────────────────────────────────
CLUSTER_CSV     = "clustering_results.csv"      # output of embeddings_and_clustering.py
EMBEDDING_CACHE = "embeddings_cache.npy"        # output of embeddings_and_clustering.py
SENTENCES_CACHE = "sentences_cache.csv"         # output of embeddings_and_clustering.py
OUTPUT_XLSX     = "metrics_results.xlsx"        # main results file
OUTPUT_CSV_FULL = "metrics_results.csv"         # same results as CSV
TOP_N              = 10   # number of keywords in top/bottom rankings per metric
MIN_CLUSTER_ACTIVE = 2    # minimum sentences for a cluster to count as active in a period
MIN_SENTENCES_PERIOD = 10 # minimum sentences in first AND last period for gain/loss analysis
                           # (prevents data sparsity from masquerading as semantic shift)


def to_decade(year):
    """Maps a year to its 10-year window label, e.g. 1971 -> '1970–1979'."""
    start = (int(year) // 10) * 10
    return f"{start}–{start + 9}"


def entropy(distribution):
    """Computes Shannon entropy (base 2) of a probability distribution."""
    p = distribution[distribution > 1e-9]
    return -np.sum(p * np.log2(p))


def cluster_distribution(df, keyword, period, n_clusters):
    """Returns a smoothed normalised cluster distribution for a keyword in a given period."""
    labels = df[(df["keyword"] == keyword) & (df["decade"] == period)]["cluster_label"].astype(int)
    counts = np.bincount(labels, minlength=n_clusters).astype(float)
    counts += 1e-9  # Laplace smoothing to avoid zero probabilities
    return counts / counts.sum()


# ══════════════════════════════════════════════════════════════════════════════
# 1. Load data
# ══════════════════════════════════════════════════════════════════════════════
print("Loading data...")

df_cluster = pd.read_csv(CLUSTER_CSV, sep=";", encoding="utf-8")
df_cluster.columns = [c.strip() for c in df_cluster.columns]
df_cluster = df_cluster[df_cluster["cluster_label"] >= 0].copy()

embeddings = np.load(EMBEDDING_CACHE)
sentences  = pd.read_csv(SENTENCES_CACHE, sep=";", encoding="utf-8")
sentences.columns = [c.strip() for c in sentences.columns]
assert len(embeddings) == len(sentences), "Cache size mismatch: embeddings vs. sentences CSV."

# Recompute decade column for APD (ensures consistency with clustering input)
sentences["decade"] = sentences["year"].apply(to_decade)

print(f"  Cluster file:  {df_cluster.shape}")
print(f"  Embeddings:    {embeddings.shape}")
print(f"  Sentences:     {sentences.shape}")

keywords = sorted(df_cluster["keyword"].unique())


# ══════════════════════════════════════════════════════════════════════════════
# 2. JSD, ED, MAV — from cluster label distributions
# ══════════════════════════════════════════════════════════════════════════════
print("\nComputing JSD, ED, and MAV...")

jsd_ed_mav_rows = []

for keyword in tqdm(keywords, desc="JSD / ED / MAV"):
    df_kw     = df_cluster[df_cluster["keyword"] == keyword]
    # Derive n_clusters from actual labels rather than trusting the stored column,
    # as the two can diverge for some keywords.
    n_clusters = int(df_kw["cluster_label"].max()) + 1
    periods    = sorted(df_kw["decade"].unique())

    for i in range(len(periods) - 1):
        p_a, p_b = periods[i], periods[i + 1]
        dist_a   = cluster_distribution(df_cluster, keyword, p_a, n_clusters)
        dist_b   = cluster_distribution(df_cluster, keyword, p_b, n_clusters)

        jsd_value = float(jensenshannon(dist_a, dist_b))
        ed_value  = float(entropy(dist_b) - entropy(dist_a))   # signed: positive = increased dispersion
        mav_value = float(np.sum(np.abs(dist_b - dist_a)))     # L1 / Total Variation Distance

        jsd_ed_mav_rows.append({
            "keyword":  keyword,
            "period_a": p_a,
            "period_b": p_b,
            "JSD":      jsd_value,
            "ED":       ed_value,
            "ED_abs":   abs(ed_value),
            "MAV":      mav_value,
        })

jsd_ed_mav_df = pd.DataFrame(jsd_ed_mav_rows)


# ══════════════════════════════════════════════════════════════════════════════
# 3. APD — from raw embeddings
# ══════════════════════════════════════════════════════════════════════════════
print("\nComputing APD...")

apd_rows = []

for keyword in tqdm(keywords, desc="APD"):
    df_kw   = sentences[sentences["keyword"] == keyword]
    periods = sorted(df_kw["decade"].unique())

    for i in range(len(periods) - 1):
        p_a, p_b = periods[i], periods[i + 1]
        idx_a    = df_kw[df_kw["decade"] == p_a].index
        idx_b    = df_kw[df_kw["decade"] == p_b].index

        if len(idx_a) == 0 or len(idx_b) == 0:
            continue

        v_a = embeddings[idx_a]
        v_b = embeddings[idx_b]

        # Mean Euclidean distance between all embedding pairs across the two periods
        distances = cdist(v_a, v_b, metric="euclidean")
        apd_value = float(np.mean(distances))

        apd_rows.append({
            "keyword":  keyword,
            "period_a": p_a,
            "period_b": p_b,
            "APD":      apd_value,
        })

apd_df = pd.DataFrame(apd_rows)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Merge and summarise per keyword
# ══════════════════════════════════════════════════════════════════════════════
print("\nMerging and summarising results...")

full_results = jsd_ed_mav_df.merge(apd_df, on=["keyword", "period_a", "period_b"], how="outer")

summary = (
    full_results.groupby("keyword")
    .agg(
        mean_JSD=("JSD",    "mean"), max_JSD=("JSD",    "max"),
        mean_ED= ("ED_abs", "mean"), max_ED= ("ED_abs", "max"),
        mean_APD=("APD",    "mean"), max_APD=("APD",    "max"),
        mean_MAV=("MAV",    "mean"), max_MAV=("MAV",    "max"),
    )
    .reset_index()
)


# ══════════════════════════════════════════════════════════════════════════════
# 5. Top / bottom rankings per metric
#    Top    = highest semantic change
#    Bottom = most stable words (lowest change)
# ══════════════════════════════════════════════════════════════════════════════
def top_bottom(df, column, n=TOP_N):
    """Returns the top-n and bottom-n keywords ranked by the given column."""
    ranked = df[["keyword", column]].dropna().sort_values(column, ascending=False)
    top    = ranked.head(n).reset_index(drop=True)
    bottom = ranked.tail(n).sort_values(column).reset_index(drop=True)
    return top, bottom

top_jsd, bottom_jsd = top_bottom(summary, "mean_JSD")
top_ed,  bottom_ed  = top_bottom(summary, "mean_ED")
top_apd, bottom_apd = top_bottom(summary, "mean_APD")
top_mav, bottom_mav = top_bottom(summary, "mean_MAV")

print(f"\nTop {TOP_N} highest change (JSD):\n{top_jsd.to_string(index=False)}")
print(f"\nTop {TOP_N} most stable (JSD):\n{bottom_jsd.to_string(index=False)}")


# ══════════════════════════════════════════════════════════════════════════════
# 6. Cluster activity per period → sense gain / loss
#
#    Because K-Means is fitted jointly per keyword across all periods, cluster
#    labels are comparable across time windows. A cluster is "active" in a period
#    if it has at least MIN_CLUSTER_ACTIVE assigned sentences.
#
#    Gain/loss = difference in active clusters: last period minus first period.
#
#    Data sparsity filter: only keywords where BOTH the first and last period have
#    at least MIN_SENTENCES_PERIOD sentences are included. Keywords below this
#    threshold are written to a separate sheet for methodological transparency.
# ══════════════════════════════════════════════════════════════════════════════
print("\nComputing cluster activity per period...")

activity_rows = []
for keyword in keywords:
    df_kw = df_cluster[df_cluster["keyword"] == keyword].copy()
    for decade, group in df_kw.groupby("decade"):
        active     = int((group["cluster_label"].value_counts() >= MIN_CLUSTER_ACTIVE).sum())
        n_sentences = len(group)
        activity_rows.append({
            "keyword":            keyword,
            "decade":             decade,
            "n_sentences":        n_sentences,
            "active_senses":      active,
        })

cluster_activity = (
    pd.DataFrame(activity_rows)
    .sort_values(["keyword", "decade"])
    .reset_index(drop=True)
)

# First and last period per keyword
first = cluster_activity.groupby("keyword").first().reset_index().rename(columns={
    "decade": "first_period", "n_sentences": "n_first", "active_senses": "active_first"
})
last  = cluster_activity.groupby("keyword").last().reset_index().rename(columns={
    "decade": "last_period",  "n_sentences": "n_last",  "active_senses": "active_last"
})

delta_df = first.merge(last, on="keyword")
delta_df["cluster_delta"] = delta_df["active_last"] - delta_df["active_first"]

# Apply data sparsity filter
sufficient   = (delta_df["n_first"] >= MIN_SENTENCES_PERIOD) & (delta_df["n_last"] >= MIN_SENTENCES_PERIOD)
delta_filtered = delta_df[sufficient].reset_index(drop=True)
excluded       = delta_df[~sufficient].reset_index(drop=True)

if len(excluded):
    print(
        f"  Sparsity filter (MIN_SENTENCES_PERIOD={MIN_SENTENCES_PERIOD}): "
        f"{len(excluded)} keywords excluded: {sorted(excluded['keyword'].tolist())}"
    )

sense_gain = delta_filtered.sort_values("cluster_delta", ascending=False).reset_index(drop=True)
sense_loss = delta_filtered.sort_values("cluster_delta", ascending=True).reset_index(drop=True)

print(f"\nSense gain (top 10):\n{sense_gain.head(10).to_string(index=False)}")
print(f"\nSense loss (top 10):\n{sense_loss.head(10).to_string(index=False)}")


# ══════════════════════════════════════════════════════════════════════════════
# 7. Save to Excel
# ══════════════════════════════════════════════════════════════════════════════
with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
    full_results.to_excel(writer,     sheet_name="All_Period_Pairs",       index=False)
    summary.to_excel(writer,          sheet_name="Summary_per_Keyword",    index=False)

    top_jsd.to_excel(writer,          sheet_name="Top_JSD",                index=False)
    bottom_jsd.to_excel(writer,       sheet_name="Bottom_JSD",             index=False)

    top_ed.to_excel(writer,           sheet_name="Top_ED",                 index=False)
    bottom_ed.to_excel(writer,        sheet_name="Bottom_ED",              index=False)

    top_apd.to_excel(writer,          sheet_name="Top_APD",                index=False)
    bottom_apd.to_excel(writer,       sheet_name="Bottom_APD",             index=False)

    top_mav.to_excel(writer,          sheet_name="Top_MAV",                index=False)
    bottom_mav.to_excel(writer,       sheet_name="Bottom_MAV",             index=False)

    cluster_activity.to_excel(writer, sheet_name="Cluster_Activity",       index=False)
    sense_gain.to_excel(writer,       sheet_name="Sense_Gain",             index=False)
    sense_loss.to_excel(writer,       sheet_name="Sense_Loss",             index=False)
    excluded.to_excel(writer,         sheet_name="Excluded_Sparse",        index=False)

print(f"\nSaved: {OUTPUT_XLSX}")


# Save key sheets as CSV for downstream scripts (sep=";", decimal=",")
full_results.to_csv(OUTPUT_CSV_FULL,    index=False, sep=";", decimal=",", encoding="utf-8")
print(f"Saved: {OUTPUT_CSV_FULL}")
print("Done.")