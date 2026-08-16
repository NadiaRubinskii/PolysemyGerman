
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# --- Configuration ---
INPUT_CSV = "clustering_results.csv"           # output of embeddings_and_clustering.py
KEYWORDS  = ["Keyword1", "Keyword2", "Keyword3"]   # keywords to export
OUTPUT_XLSX = "annotation_examples.xlsx"
PLOT_FOLDER = "plots"                          # folder for area chart PNGs

os.makedirs(PLOT_FOLDER, exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
df = pd.read_csv(INPUT_CSV, sep=";", encoding="utf-8")
df.columns = [c.strip() for c in df.columns]


# ══════════════════════════════════════════════════════════════════════════════
# Excel workbook for manual annotation
# ══════════════════════════════════════════════════════════════════════════════
wb = Workbook()
wb.remove(wb.active)

header_fill = PatternFill("solid", start_color="2F4F8F", end_color="2F4F8F")
alt_fill    = PatternFill("solid", start_color="EEF2F8", end_color="EEF2F8")
header_font = Font(name="Arial", bold=True, color="FFFFFF", size=10)
normal_font = Font(name="Arial", size=10)
thin_border = Border(
    bottom=Side(style="thin", color="CCCCCC"),
    right=Side(style="thin", color="CCCCCC"),
)

for kw in KEYWORDS:
    sub = (
        df[df["keyword"] == kw][["keyword", "decade", "sentence", "cluster_label"]]
        .copy()
        .sort_values(["decade", "cluster_label"])
        .reset_index(drop=True)
    )

    ws = wb.create_sheet(title=kw)

    # Headers — last two columns are empty fields for human annotators
    headers    = ["keyword", "decade", "sentence", "cluster_label", "annotation", "comment"]
    col_widths = [12, 12, 80, 14, 20, 30]

    for col_idx, (h, w) in enumerate(zip(headers, col_widths), start=1):
        cell = ws.cell(row=1, column=col_idx, value=h)
        cell.font      = header_font
        cell.fill      = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=False)
        ws.column_dimensions[get_column_letter(col_idx)].width = w

    ws.row_dimensions[1].height = 18

    for row_idx, row in sub.iterrows():
        excel_row = row_idx + 2
        fill = alt_fill if row_idx % 2 == 0 else None
        for col_idx, val in enumerate(
            [row["keyword"], row["decade"], row["sentence"], int(row["cluster_label"])],
            start=1,
        ):
            cell = ws.cell(row=excel_row, column=col_idx, value=val)
            cell.font      = normal_font
            cell.border    = thin_border
            cell.alignment = Alignment(wrap_text=(col_idx == 3), vertical="top")
            if fill:
                cell.fill = fill

        # Empty annotation columns
        for col_idx in [5, 6]:
            cell = ws.cell(row=excel_row, column=col_idx)
            cell.border = thin_border
            if fill:
                cell.fill = fill

    ws.freeze_panes = "A2"
    print(f"  {kw}: {len(sub)} sentences exported")

wb.save(OUTPUT_XLSX)
print(f"\nSaved: {OUTPUT_XLSX}")


# ══════════════════════════════════════════════════════════════════════════════
# Stacked area charts: cluster distribution across decades per keyword
# ══════════════════════════════════════════════════════════════════════════════
for kw in KEYWORDS:
    sub = df[df["keyword"] == kw].copy()
    if sub.empty:
        print(f"  [SKIP] '{kw}' not found in data")
        continue

    # Absolute sentence count per (decade, cluster)
    pivot = (
        sub.groupby(["decade", "cluster_label"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )

    decades    = [str(d) for d in pivot.index]
    n_clusters = len(pivot.columns)
    colors     = cm.tab10(np.linspace(0, 0.9, n_clusters))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.stackplot(
        range(len(decades)),
        [pivot[c].values for c in pivot.columns],
        labels=[f"Cluster {c}" for c in pivot.columns],
        colors=colors,
        alpha=0.85,
    )
    ax.set_xticks(range(len(decades)))
    ax.set_xticklabels(decades, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Number of Sentences", fontsize=10)
    ax.set_title(f'Sense Clusters of "{kw}" across Decades', fontsize=12)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, title="Cluster")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    filename = os.path.join(PLOT_FOLDER, f"cluster_trajectory_{kw.lower()}.png")
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {filename}")

print("\nDone.")