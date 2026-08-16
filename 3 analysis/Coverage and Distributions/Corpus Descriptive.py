
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# --- Configuration ---
INPUT_CSV = "clustering_results.csv"    # output of embeddings_and_clustering.py
OUTPUT_XLSX  = "corpus_descriptive.xlsx"

# ── Load data ─────────────────────────────────────────────────────────────────
df = pd.read_csv(INPUT_CSV, sep=";", encoding="utf-8")
df.columns     = [c.strip() for c in df.columns]
total_sentences = len(df)
all_decades     = sorted(df["decade"].unique())


# ══════════════════════════════════════════════════════════════════════════════
# 1. Corpus dominance — sentences per keyword
# ══════════════════════════════════════════════════════════════════════════════
sentences_per_kw = (
    df.groupby("keyword").size()
    .reset_index(name="n_sentences")
    .sort_values("n_sentences", ascending=False)
    .reset_index(drop=True)
)
sentences_per_kw["percent"]    = (sentences_per_kw["n_sentences"] / total_sentences * 100).round(2)
sentences_per_kw["cumulative"] = sentences_per_kw["percent"].cumsum().round(2)

print("=" * 55)
print("1. CORPUS DOMINANCE")
print("=" * 55)
print(f"  Total keywords:         {len(sentences_per_kw)}")
print(f"  Total sentences:        {total_sentences:,}")
print(f"  Sentences/keyword mean: {sentences_per_kw['n_sentences'].mean():.0f}")
print(f"                    SD:   {sentences_per_kw['n_sentences'].std():.0f}")
print(f"                    min:  {sentences_per_kw['n_sentences'].min()} ({sentences_per_kw.iloc[-1]['keyword']})")
print(f"                    max:  {sentences_per_kw['n_sentences'].max()} ({sentences_per_kw.iloc[0]['keyword']})")

top5_share = sentences_per_kw.head(5)["percent"].sum()
print(f"\n  Top-5 keywords account for {top5_share:.1f}% of all sentences:")
print(sentences_per_kw.head(5)[["keyword", "n_sentences", "percent"]].to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# 2. Coverage — decades per keyword
# ══════════════════════════════════════════════════════════════════════════════
decades_per_kw = (
    df.groupby("keyword")["decade"].nunique()
    .reset_index(name="n_decades")
    .sort_values("n_decades")
    .reset_index(drop=True)
)

complete  = (decades_per_kw["n_decades"] == len(all_decades)).sum()
gaps      = decades_per_kw[decades_per_kw["n_decades"] < len(all_decades)]

print(f"\n{'=' * 55}")
print("2. COVERAGE (decades per keyword)")
print("=" * 55)
print(f"  Available decades:      {len(all_decades)}")
print(f"  Fully covered:          {complete} / {len(decades_per_kw)} keywords")
if len(gaps):
    print(f"  With gaps ({len(gaps)} keywords):")
    print(gaps.to_string(index=False))
else:
    print("  All keywords present in all decades.")


# ══════════════════════════════════════════════════════════════════════════════
# 3. k values per keyword
#    k is constant per keyword (fitted jointly across all time windows).
# ══════════════════════════════════════════════════════════════════════════════
k_per_kw = (
    df.groupby("keyword")["n_clusters"].first()
    .reset_index().rename(columns={"n_clusters": "k"})
)

k_distribution = (
    k_per_kw["k"].value_counts()
    .reset_index().rename(columns={"count": "n_keywords"})
    .sort_values("k").reset_index(drop=True)
)
k_distribution["percent"] = (k_distribution["n_keywords"] / len(k_per_kw) * 100).round(1)

print(f"\n{'=' * 55}")
print("3. k VALUES (sense clusters per keyword)")
print("=" * 55)
print(f"  k  mean:  {k_per_kw['k'].mean():.2f}")
print(f"      SD:   {k_per_kw['k'].std():.2f}")
print(f"      min:  {k_per_kw['k'].min()}")
print(f"      max:  {k_per_kw['k'].max()}")
print(f"\n  Distribution:\n{k_distribution.to_string(index=False)}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. k values across decades
#    Since k is fixed per keyword, this shows which keywords are active per
#    decade and what their average k is.
# ══════════════════════════════════════════════════════════════════════════════
df_k = df.drop_duplicates(subset=["keyword", "decade"]).merge(k_per_kw, on="keyword")

k_per_decade = (
    df_k.groupby("decade")
    .agg(
        n_keywords=("keyword",  "nunique"),
        mean_k    =("k",        "mean"),
        median_k  =("k",        "median"),
        min_k     =("k",        "min"),
        max_k     =("k",        "max"),
    )
    .reset_index().sort_values("decade")
)
k_per_decade["mean_k"] = k_per_decade["mean_k"].round(2)

# Cross-table: how many keywords have k=2, k=3, ... per decade
k_matrix = (
    df_k.groupby(["decade", "k"]).size()
    .unstack(fill_value=0).reset_index()
)

print(f"\n{'=' * 55}")
print("4. k VALUES ACROSS DECADES")
print("=" * 55)
print(k_per_decade.to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# Save to Excel
# ══════════════════════════════════════════════════════════════════════════════
with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
    sentences_per_kw.to_excel(writer, sheet_name="Sentences_per_Keyword",  index=False)
    decades_per_kw.sort_values("n_decades").to_excel(writer, sheet_name="Coverage_per_Keyword", index=False)
    k_per_kw.sort_values("k", ascending=False).to_excel(writer, sheet_name="k_per_Keyword",    index=False)
    k_distribution.to_excel(writer,  sheet_name="k_Distribution",          index=False)
    k_per_decade.to_excel(writer,    sheet_name="k_per_Decade",            index=False)
    k_matrix.to_excel(writer,        sheet_name="k_Matrix_Decade",         index=False)
print(f"\nSaved: {OUTPUT_XLSX}")

