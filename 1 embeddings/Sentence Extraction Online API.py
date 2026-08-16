import requests
import json
import time
import os

# --- Configuration ---
WORDS_FILE       = "keywords.txt"          # plain text file with comma-separated keywords
OUTPUT_JSON      = "dwds_sentences.json"   # output JSON file
CHECKPOINT_FILE  = "dwds_checkpoint.json"  # temporary progress file (deleted on completion)

CORPUS     = "kern"    # DWDS corpus: "kern" (core), "public", etc.
DATE_START = 1900
DATE_END   = 1999
LIMIT      = 250       # sentences per keyword (public API max: 250)
SORT       = "random"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; research script)",
    "Accept": "application/json",
    "Referer": "https://www.dwds.de/",
}

# ── Load keywords ──────────────────────────────────────────────────────────────
with open(WORDS_FILE, "r", encoding="utf-8-sig") as f:
    words = [w.strip() for w in f.read().split(",") if w.strip()]

print(f"Keywords loaded: {len(words)}")

# ── Resume from checkpoint if available ───────────────────────────────────────
if os.path.exists(CHECKPOINT_FILE):
    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
        checkpoint = json.load(f)
    api_output = checkpoint["api_output"]
    done_words = set(checkpoint["done_words"])
    print(f"Resuming from checkpoint: {len(done_words)} keywords already processed.")
else:
    api_output = []
    done_words = set()

failed_words = []

# ── Fetch ──────────────────────────────────────────────────────────────────────
for word in words:
    if word in done_words:
        continue

    url = (
        f"https://www.dwds.de/r/?q={word}&view=json&corpus={CORPUS}"
        f"&date-start={DATE_START}&date-end={DATE_END}"
        f"&sort={SORT}&limit={LIMIT}&ctx=0"
    )

    success = False
    for attempt in range(3):
        try:
            response = requests.get(url, headers=HEADERS, timeout=30)

            if response.status_code != 200:
                print(f"[SKIP] {word} — HTTP {response.status_code}")
                failed_words.append(word)
                break

            if not response.text.strip():
                print(f"[SKIP] {word} — empty response")
                failed_words.append(word)
                break

            data = response.json()

            if isinstance(data, list):
                api_output.extend(data)
                print(f"[OK] {word} — {len(data)} entries")
            else:
                print(f"[WARN] {word} — unexpected response format")
                failed_words.append(word)

            success = True
            break

        except requests.exceptions.Timeout:
            print(f"[TIMEOUT] {word} — attempt {attempt + 1}/3, waiting 10s...")
            time.sleep(10)
        except requests.exceptions.JSONDecodeError:
            print(f"[SKIP] {word} — response is not valid JSON")
            failed_words.append(word)
            break
        except requests.exceptions.ConnectionError:
            print(f"[CONNFAIL] {word} — connection error, attempt {attempt + 1}/3, waiting 15s...")
            time.sleep(15)

    if not success and word not in failed_words:
        print(f"[FAIL] {word} — all attempts failed")
        failed_words.append(word)

    done_words.add(word)

    # Save checkpoint after each keyword
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump({"done_words": list(done_words), "api_output": api_output},
                  f, ensure_ascii=False)

    time.sleep(1)   # polite delay between requests

# ── Save output ────────────────────────────────────────────────────────────────
print(f"\nDone: {len(api_output)} entries total")
if failed_words:
    print(f"Failed ({len(failed_words)}): {failed_words}")

if os.path.exists(OUTPUT_JSON):
    print(f"Note: {OUTPUT_JSON} already exists — overwriting.")
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(api_output, f, ensure_ascii=False, indent=2)
print(f"Saved: {OUTPUT_JSON}")

if os.path.exists(CHECKPOINT_FILE):
    os.remove(CHECKPOINT_FILE)
    print("Checkpoint deleted.")