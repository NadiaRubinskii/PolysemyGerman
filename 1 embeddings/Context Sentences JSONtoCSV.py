import json
import pandas as pd
import re

# --- Configuration ---
INPUT_JSON      = "input.json"   # path to your DWDS API JSON file
OUTPUT_CSV      = "sentences.csv"
WINDOW_SIZE     = 10  # years per time window


def extract_year(bibl):
    """Extracts a 4-digit year from the bibliographic reference string."""
    match = re.search(r'(1[89]\d{2}|20\d{2})', bibl)
    return int(match.group(1)) if match else None


def get_decade(year, window=WINDOW_SIZE):
    """Returns the time window label for a given year, e.g. '1970–1979'."""
    start = (year // window) * window
    return f"{start}–{start + window - 1}"


def reconstruct_sentence(ctx):
    """Reconstructs a sentence from the token list in ctx_.

    Each token has a word ('w') and a whitespace flag ('ws').
    If ws == '1', a space is inserted before the token.
    """
    if not isinstance(ctx, list) or len(ctx) < 2:
        return ""
    tokens = ctx[1]
    if not isinstance(tokens, list):
        return ""
    sentence = ""
    for i, token in enumerate(tokens):
        word = token.get("w", "")
        ws   = token.get("ws", "1")
        if i == 0:
            sentence += word
        else:
            sentence += (" " + word) if ws == "1" else word
    return sentence.strip()


def extract_keyword(matches):
    """Returns the highlighted keyword (hl_ == 1) from the matches list."""
    for m in matches:
        if m.get("hl_") == 1:
            return m.get("w", "")
    return ""


# ---------------------------------------------------------------
# Load & Process
# ---------------------------------------------------------------
with open(INPUT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Entries in JSON: {len(data)}")

rows = []
skipped = 0

for entry in data:
    bibl    = entry.get("bibl", "")
    matches = entry.get("matches", [])
    ctx     = entry.get("ctx_", [])

    keyword  = extract_keyword(matches)
    year     = extract_year(bibl)
    sentence = reconstruct_sentence(ctx)

    if not keyword or not year or not sentence:
        skipped += 1
        continue

    rows.append({
        "keyword":  keyword,
        "year":     year,
        "decade":   get_decade(year),
        "sentence": sentence,
    })

df = pd.DataFrame(rows)
print(f"Extracted sentences: {len(df)}  |  Skipped: {skipped}")
print(df.head())

df.to_csv(OUTPUT_CSV, index=False, sep=";", encoding="utf-8")
print(f"Saved: {OUTPUT_CSV}")