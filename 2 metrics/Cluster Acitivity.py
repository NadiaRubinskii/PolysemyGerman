import os
import pandas as pd
import matplotlib.pyplot as plt

# --- Configuration ---
INPUT_FILE    = "clustering_results.csv"     # sentence-level clustering output
ACTIVITY_FILE = "cluster_activity.csv"       # output of compute_cluster_activity.py
OUTPUT_CSV          = "mav_per_keyword.csv"
OUTPUT_PLOT         = "plot_mav.png"                # set to None to display instead of saving
OUTPUT_TRAJECTORIES = "plot_mav_trajectories.png"   # set to None to display instead of saving
TOP_N_KEYWORDS      = 15                            # keywords shown in trajectory plot

COL_KEYWORD  = "keyword"
COL_DECADE   = "decade"
COL_CLUSTER  = "cluster_label"    # column in INPUT_FILE
COL_ACTIVE   = "active_senses"    # column in ACTIVITY_FILE

# ── Load clustering results & compute active cluster counts ────────────────────
df = pd.read_csv(INPUT_FILE, sep=";", encoding="utf-8")
df.columns = [c.strip() for c in df.columns]

# Count distinct cluster labels per (keyword, decade) = active sense clusters
active = (
    df.groupby([COL_KEYWORD, COL_DECADE])[COL_CLUSTER]
    .nunique()
    .reset_index()
    .rename(columns={COL_CLUSTER: COL_ACTIVE})
)

# Chronological sort
active["decade_start"] = active[COL_DECADE].str[:4].astype(int)
active = active.sort_values([COL_KEYWORD, "decade_start"]).reset_index(drop=True)

# ── Compute delta: change in active clusters from previous decade ──────────────
active["delta"]     = active.groupby(COL_KEYWORD)[COL_ACTIVE].diff()
active["delta_abs"] = active["delta"].abs()

# ── MAV per keyword ────────────────────────────────────────────────────────────
mav = (
    active.dropna(subset=["delta"])
    .groupby(COL_KEYWORD)["delta_abs"]
    .mean()
    .reset_index()
    .rename(columns={"delta_abs": "MAV"})
    .sort_values("MAV", ascending=False)
    .reset_index(drop=True)
)

print("=== MAV per keyword (highest volatility first) ===")
print(mav.to_string(index=False))

# ── Mean change rate per decade (across all keywords) ─────────────────────────
rate = (
    active.dropna(subset=["delta"])
    .groupby([COL_DECADE, "decade_start"])["delta_abs"]
    .mean()
    .reset_index()
    .rename(columns={"delta_abs": "mean_change"})
    .sort_values("decade_start")
    .reset_index(drop=True)
)

print("\n=== Mean change rate per decade ===")
print(rate[[COL_DECADE, "mean_change"]].to_string(index=False))
print(f"\nHighest change rate: {rate.loc[rate['mean_change'].idxmax(), COL_DECADE]}")

# ── Save CSV ───────────────────────────────────────────────────────────────────
if os.path.exists(OUTPUT_CSV):
    print(f"\nNote: {OUTPUT_CSV} already exists — overwriting.")
mav.to_csv(OUTPUT_CSV, index=False, sep=";", encoding="utf-8")
print(f"Saved: {OUTPUT_CSV}")

# ── Plot 1 + 2: Mean change rate per decade & top-15 MAV bar chart ────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(
    rate[COL_DECADE], rate["mean_change"],
    color="steelblue", marker="o", linewidth=2, markersize=6,
)
axes[0].fill_between(rate[COL_DECADE], rate["mean_change"], alpha=0.15, color="steelblue")
axes[0].set_title("Mean Variation of Active Clusters by Decade")
axes[0].set_xlabel("Decade")
axes[0].set_ylabel("Mean Absolute Variation")
axes[0].tick_params(axis="x", rotation=45)
axes[0].spines[["top", "right"]].set_visible(False)

top15 = mav.head(15)
axes[1].barh(top15[COL_KEYWORD][::-1], top15["MAV"][::-1],
             color="skyblue", edgecolor="white")
axes[1].set_title("Top 15 Keywords by MAV")
axes[1].set_xlabel("MAV (Mean Absolute Volatility)")
axes[1].spines[["top", "right"]].set_visible(False)

plt.tight_layout()

if OUTPUT_PLOT:
    if os.path.exists(OUTPUT_PLOT):
        print(f"Note: {OUTPUT_PLOT} already exists — overwriting.")
    plt.savefig(OUTPUT_PLOT, dpi=150)
    print(f"Saved: {OUTPUT_PLOT}")
else:
    plt.show()

# ── Plot 3: Cluster trajectories from cluster_activity.csv ────────────────────
# Reads active_senses from the pre-computed activity file so the trajectory
# reflects the true populated cluster counts, not the raw sentence-level data.
activity = pd.read_csv(ACTIVITY_FILE, sep=";", encoding="utf-8")
activity.columns = [c.strip() for c in activity.columns]
activity["decade_start"] = activity[COL_DECADE].str[:4].astype(int)
activity = activity.sort_values([COL_KEYWORD, "decade_start"]).reset_index(drop=True)

top_keywords = mav.head(TOP_N_KEYWORDS)[COL_KEYWORD].tolist()
colors = plt.cm.tab10.colors

fig, ax = plt.subplots(figsize=(12, 6))
for i, kw in enumerate(top_keywords):
    kw_df = activity[activity[COL_KEYWORD] == kw].sort_values("decade_start")
    ax.plot(
        kw_df[COL_DECADE],
        kw_df[COL_ACTIVE],
        marker="o",
        linewidth=2,
        markersize=5,
        color=colors[i % len(colors)],
        label=kw,
    )

ax.set_title(f"Trajectories of Active Clusters — Top {TOP_N_KEYWORDS} Keywords by MAV")
ax.set_xlabel("Decade")
ax.set_ylabel("Active Sense Clusters")
ax.tick_params(axis="x", rotation=45)
ax.legend(loc="upper right", fontsize=9, framealpha=0.7)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()

if OUTPUT_TRAJECTORIES:
    if os.path.exists(OUTPUT_TRAJECTORIES):
        print(f"Note: {OUTPUT_TRAJECTORIES} already exists — overwriting.")
    plt.savefig(OUTPUT_TRAJECTORIES, dpi=150)
    print(f"Saved: {OUTPUT_TRAJECTORIES}")
else:
    plt.show()