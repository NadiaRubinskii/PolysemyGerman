import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

# --- Configuration ---
PSYCHO_NORMS_FILE = "Norms.xlsx"                # psycholinguistic norms per keyword
CLUSTER_FILE      = "clustering_results.csv"    # output of embeddings_and_clustering.py
METRICS_FILE      = "metrics_results.csv"       # output of compute_metrics.py
METRICS_SEP       = ";"
METRICS_DECIMAL   = ","

OUTPUT_HEATMAP         = "plot_correlation_heatmap.png"
OUTPUT_HEATMAP_METRICS = "plot_correlation_metrics.png"
OUTPUT_KDIST           = "plot_k_distribution.png"
OUTPUT_CSV             = "correlation_results.csv"

# Column names — adjust if your files use different headers
COL_KEYWORD = "keyword"
COL_AOA     = "AoA"
COL_CONC    = "Concreteness"
COL_IMG     = "Imageability"
COL_FREQ    = "Frequency"
COL_SENSES  = "Senses"
COL_SUBJ    = "Senses Subjective"
COL_JSD     = "JSD"
COL_ED_ABS  = "ED_abs"
COL_APD     = "APD"
COL_MAV     = "MAV"
COL_ACTIVE  = "n_clusters"   # active cluster column in CLUSTER_FILE

# Variable order in the heatmap (Y = predictors, X = metrics)
PSYCHO_VARS = [COL_AOA, COL_CONC, COL_IMG, COL_FREQ, COL_SENSES, COL_SUBJ]
METRIC_VARS = ["mean_k", COL_JSD, COL_ED_ABS, COL_APD, COL_MAV]


def significance_stars(p):
    """Returns APA-style significance stars for a given p-value."""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return ""


# ── Load data ─────────────────────────────────────────────────────────────────
psycho = pd.read_excel(PSYCHO_NORMS_FILE)
psycho.columns = psycho.columns.str.strip()
psycho = psycho.rename(columns={
    "Keyword":               COL_KEYWORD,
    "Subjective Impression": COL_SUBJ,
    "Imageability":          COL_IMG,
})

metrics = pd.read_csv(METRICS_FILE, sep=METRICS_SEP, decimal=METRICS_DECIMAL, encoding="utf-8")
for col in [COL_JSD, COL_ED_ABS, COL_APD]:
    if col in metrics.columns:
        metrics[col] = pd.to_numeric(
            metrics[col].astype(str).str.replace(",", ".", regex=False), errors="coerce"
        )

cluster = pd.read_csv(CLUSTER_FILE, sep=";", encoding="utf-8")

# ── Aggregate metrics and cluster counts per keyword ─────────────────────────
mean_metrics = (
    metrics.groupby(COL_KEYWORD)[[COL_JSD, COL_ED_ABS, COL_APD]]
    .mean().reset_index()
)

mean_k = (
    cluster.groupby("keyword")[COL_ACTIVE]
    .mean().reset_index()
    .rename(columns={COL_ACTIVE: "mean_k", "keyword": COL_KEYWORD})
)

# ── Merge all sources ─────────────────────────────────────────────────────────
df = psycho.merge(mean_metrics, on=COL_KEYWORD, how="inner")
df = df.merge(mean_k, on=COL_KEYWORD, how="inner")
print(f"Keywords after merge: {len(df)}")

# ── Spearman correlations ─────────────────────────────────────────────────────
df_corr = df[PSYCHO_VARS + METRIC_VARS].dropna()

rho_matrix = pd.DataFrame(index=PSYCHO_VARS, columns=METRIC_VARS, dtype=float)
p_matrix   = pd.DataFrame(index=PSYCHO_VARS, columns=METRIC_VARS, dtype=float)

for v1 in PSYCHO_VARS:
    for v2 in METRIC_VARS:
        rho, p = spearmanr(df_corr[v1], df_corr[v2])
        rho_matrix.loc[v1, v2] = round(rho, 3)
        p_matrix.loc[v1, v2]   = p

# Cell annotations: ρ value + significance stars on second line
annot = pd.DataFrame(index=PSYCHO_VARS, columns=METRIC_VARS, dtype=str)
for v1 in PSYCHO_VARS:
    for v2 in METRIC_VARS:
        rho  = rho_matrix.loc[v1, v2]
        p    = p_matrix.loc[v1, v2]
        stars = significance_stars(p)
        annot.loc[v1, v2] = f"{rho:.2f}\n{stars}" if stars else f"{rho:.2f}\n"

# ── Heatmap ───────────────────────────────────────────────────────────────────
# Rename columns for display (italics via math mode, absolute value notation)
rho_plot  = rho_matrix.rename(columns={"mean_k": "mean $k$", "ED_abs": "|ED|"})
annot_plot = pd.DataFrame(annot.values, index=rho_plot.index, columns=rho_plot.columns)

fig, ax = plt.subplots(figsize=(10, 5))
sns.heatmap(
    rho_plot.astype(float),
    annot=annot_plot.values,
    fmt="",
    cmap="RdBu_r",
    center=0, vmin=-1, vmax=1,
    ax=ax,
    linewidths=0.5,
    annot_kws={"size": 9, "va": "center"},
)
ax.set_title(
    "Spearman Correlation: Psycholinguistic Variables vs. Semantic Change Metrics\n"
    "* p < .05   ** p < .01   *** p < .001",
    fontsize=11,
)
ax.set_xlabel("Metrics")
ax.set_ylabel("Psycholinguistic Variables")
plt.tight_layout()

if os.path.exists(OUTPUT_HEATMAP):
    print(f"Note: {OUTPUT_HEATMAP} already exists — overwriting.")
plt.savefig(OUTPUT_HEATMAP, dpi=150)
plt.close()
print(f"Saved: {OUTPUT_HEATMAP}")

# ── Save correlation table ────────────────────────────────────────────────────
rows = []
for v1 in PSYCHO_VARS:
    for v2 in METRIC_VARS:
        rows.append({
            "Predictor":   v1,
            "Metric":      v2,
            "rho":         round(rho_matrix.loc[v1, v2], 3),
            "p":           round(p_matrix.loc[v1, v2], 4),
            "Significance": significance_stars(p_matrix.loc[v1, v2]) or "n.s.",
        })
pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False, sep=";", encoding="utf-8")
print(f"Saved: {OUTPUT_CSV}")

# ── Metric × metric triangular heatmap ───────────────────────────────────────
# Display labels for axes
METRIC_LABELS = {"mean_k": "mean $k$", "ED_abs": "|ED|"}
metric_display = [METRIC_LABELS.get(v, v) for v in METRIC_VARS]

df_metrics = df_corr[METRIC_VARS].copy()
n_metrics   = len(METRIC_VARS)

rho_met = pd.DataFrame(index=METRIC_VARS, columns=METRIC_VARS, dtype=float)
p_met   = pd.DataFrame(index=METRIC_VARS, columns=METRIC_VARS, dtype=float)

for v1 in METRIC_VARS:
    for v2 in METRIC_VARS:
        if v1 == v2:
            rho_met.loc[v1, v2] = 1.0
            p_met.loc[v1, v2]   = 0.0
        else:
            rho, p = spearmanr(df_metrics[v1], df_metrics[v2])
            rho_met.loc[v1, v2] = round(rho, 3)
            p_met.loc[v1, v2]   = p

# Annotation: ρ + stars; diagonal shows 1.00 without stars
annot_met = pd.DataFrame(index=METRIC_VARS, columns=METRIC_VARS, dtype=str)
for v1 in METRIC_VARS:
    for v2 in METRIC_VARS:
        rho   = rho_met.loc[v1, v2]
        p     = p_met.loc[v1, v2]
        stars = significance_stars(p) if v1 != v2 else ""
        annot_met.loc[v1, v2] = f"{rho:.2f}\n{stars}" if stars else f"{rho:.2f}\n"

# Upper-triangle mask (keep diagonal visible)
mask = np.triu(np.ones((n_metrics, n_metrics), dtype=bool), k=1)

rho_met_plot   = rho_met.copy()
rho_met_plot.index   = metric_display
rho_met_plot.columns = metric_display
annot_met_plot = pd.DataFrame(
    annot_met.values, index=metric_display, columns=metric_display
)

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(
    rho_met_plot.astype(float),
    annot=annot_met_plot.values,
    fmt="",
    mask=mask,
    cmap="RdBu_r",
    center=0, vmin=-1, vmax=1,
    ax=ax,
    linewidths=0.5,
    annot_kws={"size": 9, "va": "center"},
)
ax.set_title(
    "Spearman Correlation: Semantic Change Metrics\n"
    "* p < .05   ** p < .01   *** p < .001",
    fontsize=11,
)
ax.set_xlabel("Metrics")
ax.set_ylabel("Metrics")
plt.tight_layout()

if os.path.exists(OUTPUT_HEATMAP_METRICS):
    print(f"Note: {OUTPUT_HEATMAP_METRICS} already exists — overwriting.")
plt.savefig(OUTPUT_HEATMAP_METRICS, dpi=150)
plt.close()
print(f"Saved: {OUTPUT_HEATMAP_METRICS}")


# ── Histogram: distribution of raw active cluster counts ─────────────────────
k_raw = cluster[COL_ACTIVE].dropna()
k_min = int(k_raw.min())
k_max = int(k_raw.max())
bins  = np.arange(k_min - 0.5, k_max + 1.5, 1)   # bins centred on integers

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(k_raw, bins=bins, color="steelblue", edgecolor="white", linewidth=0.5)
ax.axvline(k_raw.mean(), color="coral", linewidth=1.5, linestyle="--",
           label=f"Mean = {k_raw.mean():.2f}")
ax.set_title("Distribution of Active Clusters k (all Decades & Keywords)")
ax.set_xlabel("k (active clusters)")
ax.set_ylabel("Count (Keyword × Decade)")
ax.set_xticks(np.arange(k_min, k_max + 1, 1))
ax.legend()
plt.tight_layout()

if os.path.exists(OUTPUT_KDIST):
    print(f"Note: {OUTPUT_KDIST} already exists — overwriting.")
plt.savefig(OUTPUT_KDIST, dpi=150)
plt.close()
print(f"Saved: {OUTPUT_KDIST}")