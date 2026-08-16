import pandas as pd
import re

# --- Configuration ---
INPUT_CSV  =  "sentences.csv"  # path to your sentences.csv file
OUTPUT_CSV = "sentences_deduplicated.csv"
SEP        = ";"


def clean_sentence(text):
    """Removes punctuation and special characters from a sentence.

    Keeps letters (including German umlauts), digits, and single spaces.
    Multiple spaces are collapsed into one.
    """
    if not isinstance(text, str):
        return text
    text = re.sub(r'[^\w\s]', '', text)   # remove punctuation & special chars
    text = re.sub(r'\d+', '', text)        # remove digits
    text = re.sub(r'\s+', ' ', text)       # collapse multiple spaces
    return text.strip()


# ---------------------------------------------------------------
# Load
# ---------------------------------------------------------------
df = pd.read_csv(INPUT_CSV, sep=SEP, encoding="utf-8")
print(f"Rows before cleaning & deduplication: {len(df)}")

# ---------------------------------------------------------------
# Clean sentence column
# ---------------------------------------------------------------
df["sentence"] = df["sentence"].apply(clean_sentence)

# ---------------------------------------------------------------
# Deduplicate
# Removes rows where all column values are identical;
# keeps only the first occurrence of each unique row.
# ---------------------------------------------------------------
df_dedup = df.drop_duplicates()
print(f"Rows after deduplication:              {len(df_dedup)}")
print(f"Removed:                               {len(df) - len(df_dedup)}")

# ---------------------------------------------------------------
# Save
# ---------------------------------------------------------------
df_dedup.to_csv(OUTPUT_CSV, index=False, sep=SEP, encoding="utf-8")
print(f"Saved: {OUTPUT_CSV}")