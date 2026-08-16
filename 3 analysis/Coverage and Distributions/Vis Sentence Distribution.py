
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# --- Configuration ---
INPUT_CSV  = "clustering_results.csv"       # output of embeddings_and_clustering.py
OUTPUT_CSV = "decade_distribution.csv"      # sentence counts per decade
OUTPUT_BAR = "decade_barplot.png"           # bar chart of sentence counts per decade

# ── Load & aggregate ──────────────────────────────────────────────────────────
df = pd.read_csv(INPUT_CSV, sep=";", encoding="utf-8")
df.columns = [c.strip() for c in df.columns]

distribution = (
    df.groupby("decade")
    .size()
    .reset_index(name="n_sentences")
    .sort_values("decade")
    .reset_index(drop=True)
)
distribution["percent"] = (
    distribution["n_sentences"] / distribution["n_sentences"].sum() * 100
).round(2)

# Extract decade start year for numeric x-axis ("1920–1929" → 1920)
distribution["year_start"] = distribution["decade"].str.extract(r"(\d{4})").astype(int)

print(f"Total: {distribution['n_sentences'].sum()} sentences\n")
print(distribution.to_string(index=False))

distribution.to_csv(OUTPUT_CSV, index=False, sep=";", encoding="utf-8")
print(f"\nSaved: {OUTPUT_CSV}")


# ── Plot 1: Bar chart ─────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(13, 5))

colors = plt.cm.Blues(np.linspace(0.35, 0.85, len(distribution)))
bars   = ax.bar(distribution["decade"], distribution["n_sentences"],
                color=colors, edgecolor="white", linewidth=0.6)

# Annotate each bar with count and percentage
for bar, n, p in zip(bars, distribution["n_sentences"], distribution["percent"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + distribution["n_sentences"].max() * 0.01,
        f"{n}\n({p}%)",
        ha="center", va="bottom", fontsize=7.5, color="#333333",
    )

ax.set_xlabel("Decade", fontsize=11, labelpad=8)
ax.set_ylabel("Number of Sentences", fontsize=11)
ax.set_title("Sentence Distribution across Decades", fontsize=13, pad=12)
ax.tick_params(axis="x", rotation=45, labelsize=9)
ax.tick_params(axis="y", labelsize=9)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
ax.spines[["top", "right"]].set_visible(False)
ax.set_axisbelow(True)
ax.yaxis.grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig(OUTPUT_BAR, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved: {OUTPUT_BAR}")

