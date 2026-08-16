
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

# --- Configuration ---
INPUT_CSV = "clustering_results.csv"    # output of embeddings_and_clustering.py
MIN_CLUSTER_ACTIVE = 2   # minimum sentences for a cluster to count as active

# ── Load data ─────────────────────────────────────────────────────────────────
df = pd.read_csv(INPUT_CSV, sep=";", encoding="utf-8")
df.columns = [c.strip() for c in df.columns]

# ── Active clusters and sentence count per (keyword, decade) ──────────────────
activity_rows = []
for (keyword, decade), group in df.groupby(["keyword", "decade"]):
    active     = int((group["cluster_label"].value_counts() >= MIN_CLUSTER_ACTIVE).sum())
    n_sentences = len(group)
    activity_rows.append({
        "decade":          decade,
        "keyword":         keyword,
        "active_clusters": active,
        "n_sentences":     n_sentences,
    })

activity_df = pd.DataFrame(activity_rows)

# ── Summary statistics per decade ─────────────────────────────────────────────
stats = (
    activity_df.groupby("decade")["active_clusters"]
    .agg(min="min", max="max", mean="mean", median="median")
    .round(2).reset_index().sort_values("decade")
)
print("Active clusters per decade:")
print(stats.to_string(index=False))
stats.to_csv("active_clusters_per_decade.csv", sep=";", index=False, encoding="utf-8")
print("\nSaved: active_clusters_per_decade.csv")


# ══════════════════════════════════════════════════════════════════════════════
# Correlation analysis: sentence count vs. active clusters per decade
#
# Aggregated at decade level (mean per decade), then correlates the 10 decade
# means — tests whether decades with less corpus data systematically yield
# fewer active sense clusters (potential data sparsity confound).
# ══════════════════════════════════════════════════════════════════════════════
total_sentences = activity_df["n_sentences"].sum()

# Per-decade Spearman: within each decade, across all keywords
corr_rows = []
for decade, group in activity_df.groupby("decade"):
    if len(group) < 3:
        continue
    r, p             = spearmanr(group["n_sentences"], group["active_clusters"])
    n_sentences_dec  = group["n_sentences"].sum()
    corr_rows.append({
        "decade":               decade,
        "pct_sentences":        round(n_sentences_dec / total_sentences * 100, 2),
        "mean_active_clusters": round(group["active_clusters"].mean(), 2),
        "spearman_r":           round(r, 3),
        "p":                    round(p, 4),
        "n_keywords":           len(group),
    })

corr_df = pd.DataFrame(corr_rows).sort_values("decade").reset_index(drop=True)

print(f"\n{'=' * 65}")
print("Sentence coverage, mean active clusters, Spearman r per decade")
print("=" * 65)
print(corr_df[["decade", "pct_sentences", "mean_active_clusters", "spearman_r", "p"]].to_string(index=False))

corr_df.to_csv("correlation_sentences_clusters.csv", sep=";", index=False, encoding="utf-8")
print("\nSaved: correlation_sentences_clusters.csv")

# Overall correlation across decade means
r_p, p_p = pearsonr(corr_df["pct_sentences"], corr_df["mean_active_clusters"])
r_s, p_s = spearmanr(corr_df["pct_sentences"], corr_df["mean_active_clusters"])
print(f"\nOverall correlation (decade means, n={len(corr_df)}):")
print(f"  Pearson  r = {r_p:.3f}  (p = {p_p:.4f})")
print(f"  Spearman r = {r_s:.3f}  (p = {p_s:.4f})")


# ── Scatter plot: sentence density vs. mean active clusters per decade ─────────
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(corr_df["pct_sentences"], corr_df["mean_active_clusters"],
           color="#2980b9", s=70, zorder=3)

for _, row in corr_df.iterrows():
    ax.annotate(row["decade"], (row["pct_sentences"], row["mean_active_clusters"]),
                textcoords="offset points", xytext=(5, 4), fontsize=8)

ax.set_xlabel("Sentence Distribution per Decade (%)", fontsize=10)
ax.set_ylabel("Mean Active Clusters (k) per Decade", fontsize=10)
ax.set_title(
    f"Data Quantity vs. Active Clusters\n"
    f"Pearson r = {r_p:.3f},  Spearman r = {r_s:.3f}",
    fontsize=11,
)
ax.spines[["top", "right"]].set_visible(False)
ax.yaxis.grid(True, linestyle="--", alpha=0.4)
ax.xaxis.grid(True, linestyle="--", alpha=0.4)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig("plot_data_quantity_vs_clusters.png", dpi=300, bbox_inches="tight")
plt.close()
print("Saved: plot_data_quantity_vs_clusters.png")