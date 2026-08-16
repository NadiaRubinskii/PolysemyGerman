import pandas as pd

# --- Configuration ---
INPUT_CSV   = "clustering_results.csv"   # output of embeddings_and_clustering.py
OUTPUT_CSV  = "decade_coverage.csv"      # keywords flagged for insufficient coverage
OUTPUT_XLSX = "decade_coverage.xlsx"     # same as CSV, formatted as Excel

TARGET_DECADES = [
    "1900–1909", "1910–1919", "1920–1929", "1930–1939", "1940–1949",
    "1950–1959", "1960–1969", "1970–1979", "1980–1989", "1990–1999",
]
MIN_DECADES = 9   # keywords with fewer attested decades are flagged

# ---------------------------------------------------------------
# Load & check coverage
# ---------------------------------------------------------------
df = pd.read_csv(INPUT_CSV, sep=";", encoding="utf-8")

results = []
for keyword, group in df.groupby("keyword"):
    attested = set(group["decade"].unique()) & set(TARGET_DECADES)
    missing  = [d for d in TARGET_DECADES if d not in attested]
    results.append({
        "keyword":          keyword,
        "n_decades":        len(attested),
        "attested_decades": "; ".join(sorted(attested)),
        "missing_decades":  "; ".join(missing) if missing else "–",
    })

results_df   = pd.DataFrame(results).sort_values("n_decades")
incomplete   = results_df[results_df["n_decades"] < MIN_DECADES]

# ---------------------------------------------------------------
# Report
# ---------------------------------------------------------------
print(f"Keywords with fewer than {MIN_DECADES} attested decades: {len(incomplete)}\n")
print(f"{'Keyword':<25} {'Attested':>8}  Attested decades")
print("-" * 80)
for _, row in incomplete.iterrows():
    print(f"{row['keyword']:<25} {row['n_decades']:>8}  {row['attested_decades']}")

# ---------------------------------------------------------------
# Save
# ---------------------------------------------------------------
incomplete.to_csv(OUTPUT_CSV, sep=";", index=False, encoding="utf-8")
print(f"\nSaved: {OUTPUT_CSV}")

incomplete.to_excel(OUTPUT_XLSX, index=False)
print(f"Saved: {OUTPUT_XLSX}")