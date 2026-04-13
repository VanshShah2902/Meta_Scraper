import requests
import csv
import os
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
ACCESS_TOKEN  = "EAAZCplZCzdsMsBQw0Enq52aoanvD4ekRN5WsM4b6yR42qspfGfsGpN56lfRgGsiR8adU7my4hqjNysCFeZBAYdTNse8mXS04Ga3aCtqocJ163ZCNaU7oiRSZAwZBQizKuZCx7MAB8tpwL7w1bWLGXzIc9De5N8zZCzVcYxdxvMpErWYcgZAIawTvZBnAnrvdA1GyH5VOcqc4pwtzRzI98WD7mAgp592G6y5rEQZBBLM9EGZAs3LMViW8uZAhosC9fUlpP4KWcGSHZBkkBOGbw5msWy7D7DS2UZD"
API_VERSION   = "v25.0"
BASE_URL      = f"https://graph.facebook.com/{API_VERSION}"

# Time range for insights
TIME_RANGE    = {"since": "2024-01-01", "until": "2025-12-31"}

# Input / output files
INPUT_CSV     = "ads_dataset.csv"
OUTPUT_CSV    = "ads_dataset_with_metrics.csv"

# Columns to fetch from the Insights API
INSIGHT_FIELDS = "impressions,clicks,ctr,cpc,spend,frequency"

# ─────────────────────────────────────────────
# FETCH INSIGHTS FOR A SINGLE AD
# ─────────────────────────────────────────────
def fetch_insights(ad_id: str) -> dict:
    """
    Call /{ad_id}/insights and return the first data element as a dict.
    Returns an empty dict if the API returns no data or an error.
    """
    url = f"{BASE_URL}/{ad_id}/insights"
    params = {
        "access_token": ACCESS_TOKEN,
        "fields": INSIGHT_FIELDS,
        "time_range": str(TIME_RANGE).replace("'", '"'),   # JSON-style string
    }

    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json().get("data", [])
        if data:
            return data[0]          # First (and only) element for a fixed time range
        else:
            print(f"  [WARN] No insights for ad {ad_id} (never delivered in range)")
            return {}
    except requests.exceptions.RequestException as e:
        print(f"  [ERROR] Request error for ad {ad_id}: {e}")
        return {}

# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────
def main():
    # 1. Read the existing CSV
    if not os.path.exists(INPUT_CSV):
        print(f"ERROR: {INPUT_CSV} not found. Run extract_ads.py first.")
        return

    with open(INPUT_CSV, newline="", encoding="utf-8") as f:
        reader  = csv.DictReader(f)
        rows    = list(reader)
        columns = reader.fieldnames

    print(f"Loaded {len(rows)} ads from {INPUT_CSV}")

    # 2. Ensure output columns exist
    metric_cols = ["impressions", "clicks", "ctr", "cpc", "spend", "frequency"]
    for col in metric_cols:
        if col not in columns:
            columns.append(col)

    # 3. Fetch insights for every ad and update the row
    updated_rows = []
    for row in tqdm(rows, desc="Fetching insights"):
        ad_id = row["ad_id"]
        print(f"\n>> Processing ad_id: {ad_id}  ({row.get('ad_name', '')})")

        insights = fetch_insights(ad_id)

        # Overwrite metric columns with fresh API values (0 if missing)
        row["impressions"] = insights.get("impressions", 0)
        row["clicks"]      = insights.get("clicks",      0)
        row["ctr"]         = insights.get("ctr",         0)
        row["cpc"]         = insights.get("cpc",         0)
        row["spend"]       = insights.get("spend",       0)
        row["frequency"]   = insights.get("frequency",   0)

        updated_rows.append(row)

    # 4. Write enriched dataset
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(updated_rows)

    print(f"\n[DONE] Saved enriched dataset -> {OUTPUT_CSV}  ({len(updated_rows)} rows)")

if __name__ == "__main__":
    main()
