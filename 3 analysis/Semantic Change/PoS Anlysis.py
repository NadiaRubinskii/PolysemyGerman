import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

# --- Configuration ---
PSYCHO_FILE  = "Norms.xlsx"              # psycholinguistic norms per keyword
METRICS_FILE = "metrics_results.csv"     # output of compute_metrics.py
METRICS_SEP  = ";"
METRICS_DEC  = ","
PLOT_FOLDER  = "plots_pos"

# Column names — adjust if your files use different headers
COL_KEYWORD = "keyword"
COL_PERIOD_A = "period_a"
COL_PERIOD_B = "period_b"
COL_JSD     = "JSD"
COL_ED_ABS  = "ED_abs"
COL_APD     = "APD"
COL_POS     = "Part of Speech"

# Fixed colour scale limits per metric (theoretically grounded ranges)
METRIC_SCALES = {
    COL_JSD:    (0, 0.5),
    COL_ED_ABS: (0, 0.5),
    COL_APD:    (0, 0.25),
}

METRIC_LABELS = {
    COL_JSD:    "JSD",
    COL_ED_ABS: "|ED|",
    COL_APD:    "APD",
}

HEATMAP_FILENAMES = {
    COL_JSD:    "heatmap_pos_jsd.png",
    COL_ED_ABS: "heatmap_pos_ed.png",
    COL_APD:    "heatmap_pos_apd.png",
}

os.makedirs(PLOT_FOLDER, exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────────
psycho = pd.read_excel(PSYCHO_FILE)
psycho.columns = psycho.columns.str.strip()

metrics = pd.read_csv(METRICS_FILE, sep=METRICS_SEP, decimal=METRICS_DEC, encoding="utf-8")
metrics.columns = [c.strip() for c in metrics.columns]

# Ensure metric columns are numeric (handles "," decimal if not caught by decimal=)
for col in [COL_JSD, COL_ED_ABS, COL_APD]:
    if col in metrics.columns:
        metrics[col] = pd.to_numeric(
            metrics[col].astype(str).str.replace(",", ".", regex=False), errors="coerce"
        )

# ── PoS heatmaps ──────────────────────────────────────────────────────────────
# Merge metrics with PoS labels, then average per (PoS, decade transition).
# Only consecutive decade pairs are shown (periode_b starts exactly 10 years
# after periode_a), so long-distance comparisons are excluded.
metrics_pos = metrics.merge(
    psycho[["Keyword", COL_POS]],
    left_on=COL_KEYWORD, right_on="Keyword",
    how="inner"
)

metrics_pos["transition"] = (
    metrics_pos[COL_PERIOD_A].str[:4] + "–" + metrics_pos[COL_PERIOD_B].str[:4]
)

metrics_pos["a_start"] = metrics_pos[COL_PERIOD_A].str[:4].astype(int)
metrics_pos["b_start"] = metrics_pos[COL_PERIOD_B].str[:4].astype(int)
metrics_pos = metrics_pos[metrics_pos["b_start"] == metrics_pos["a_start"] + 10]

transitions = sorted(metrics_pos["transition"].unique().tolist())

for metric in [COL_JSD, COL_ED_ABS, COL_APD]:
    label = METRIC_LABELS[metric]
    pivot = metrics_pos.pivot_table(
        index=COL_POS, columns="transition", values=metric, aggfunc="mean"
    )[transitions]

    vmin, vmax = METRIC_SCALES[metric]
    fig, ax = plt.subplots(figsize=(14, 3))
    sns.heatmap(
        pivot,
        ax=ax,
        cmap="YlOrRd",
        annot=True,
        fmt=".2f",
        vmin=vmin,
        vmax=vmax,
        cbar_kws={"label": label},
        linewidths=0.5,
    )
    ax.set_title(f"Mean {label} by Part of Speech & Decade Transition")
    ax.set_xlabel("Decade Transition")
    ax.set_ylabel("Part of Speech")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()

    path = os.path.join(PLOT_FOLDER, HEATMAP_FILENAMES[metric])
    if os.path.exists(path):
        print(f"Note: {path} already exists — overwriting.")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

# ── Violin plot — metric distributions by PoS ─────────────────────────────────
# Uses mean per-keyword metrics (aggregated across all period pairs).
# Each panel shows one metric; each violin corresponds to one PoS category.
mean_metrics = (
    metrics.groupby(COL_KEYWORD)[[COL_JSD, COL_ED_ABS, COL_APD]]
    .mean()
    .reset_index()
)

df = psycho.merge(mean_metrics, left_on="Keyword", right_on=COL_KEYWORD, how="inner")
df_pos = df.dropna(subset=[COL_POS, COL_JSD, COL_ED_ABS, COL_APD])

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, metric in zip(axes, [COL_JSD, COL_ED_ABS, COL_APD]):
    label = METRIC_LABELS[metric]
    sns.violinplot(
        data=df_pos,
        x=COL_POS,
        y=metric,
        ax=ax,
        palette="pastel",
        inner="box",
    )
    ax.set_title(f"{label} by Part of Speech")
    ax.set_xlabel("Part of Speech")
    ax.set_ylabel(f"{label} (keyword mean)")
    ax.tick_params(axis="x", rotation=30)
    ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()

path = os.path.join(PLOT_FOLDER, "pos_violinplot.png")
if os.path.exists(path):
    print(f"Note: {path} already exists — overwriting.")
plt.savefig(path, dpi=150)
plt.close()
print(f"Saved: {path}")

print(f"\nAll plots saved to: {PLOT_FOLDER}/")