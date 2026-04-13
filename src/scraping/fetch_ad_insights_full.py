import requests
import csv
import os
import datetime
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
ACCESS_TOKEN = "EAAZCplZCzdsMsBQw0Enq52aoanvD4ekRN5WsM4b6yR42qspfGfsGpN56lfRgGsiR8adU7my4hqjNysCFeZBAYdTNse8mXS04Ga3aCtqocJ163ZCNaU7oiRSZAwZBQizKuZCx7MAB8tpwL7w1bWLGXzIc9De5N8zZCzVcYxdxvMpErWYcgZAIawTvZBnAnrvdA1GyH5VOcqc4pwtzRzI98WD7mAgp592G6y5rEQZBBLM9EGZAs3LMViW8uZAhosC9fUlpP4KWcGSHZBkkBOGbw5msWy7D7DS2UZD"
API_VERSION  = "v25.0"
BASE_URL     = f"https://graph.facebook.com/{API_VERSION}"

INPUT_CSV    = "ads_dataset.csv"
OUTPUT_CSV   = "ads_dataset_with_metrics_full_history.csv"

INSIGHT_FIELDS = "impressions,clicks,ctr,cpc,spend,frequency"

# Dynamic date range — from account launch until today
SINCE_DATE = "2015-01-01"
UNTIL_DATE = str(datetime.date.today())         # e.g. "2026-03-12"

print(f"Fetching insights from {SINCE_DATE} to {UNTIL_DATE}")

# ─────────────────────────────────────────────
# FETCH INSIGHTS FOR A SINGLE AD
# ─────────────────────────────────────────────
def fetch_insights(ad_id: str) -> dict:
    """Call /{ad_id}/insights with full history range and return first data element."""
    # Build URL manually so time_range JSON is NOT percent-encoded by requests
    time_range_json = f'{{"since":"{SINCE_DATE}","until":"{UNTIL_DATE}"}}'
    url = (
        f"{BASE_URL}/{ad_id}/insights"
        f"?access_token={ACCESS_TOKEN}"
        f"&fields={INSIGHT_FIELDS}"
        f"&time_range={time_range_json}"
    )
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        data = response.json().get("data", [])
        if data:
            return data[0]
        return {}
    except requests.exceptions.RequestException as e:
        print(f"  [ERROR] {ad_id}: {e}")
        return {}

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    if not os.path.exists(INPUT_CSV):
        print(f"ERROR: {INPUT_CSV} not found.")
        return

    # Read existing CSV
    with open(INPUT_CSV, newline="", encoding="utf-8") as f:
        reader  = csv.DictReader(f)
        rows    = list(reader)
        columns = reader.fieldnames

    # Ensure metric columns exist in header
    metric_cols = ["impressions", "clicks", "ctr", "cpc", "spend", "frequency"]
    for col in metric_cols:
        if col not in columns:
            columns.append(col)

    print(f"Loaded {len(rows)} ads from {INPUT_CSV}\n")

    updated_rows    = []
    ads_with_data   = 0
    ads_zero        = 0

    for row in tqdm(rows, desc="Fetching insights"):
        ad_id = row["ad_id"]

        insights = fetch_insights(ad_id)

        imp = insights.get("impressions", 0)
        row["impressions"] = imp
        row["clicks"]      = insights.get("clicks",    0)
        row["ctr"]         = insights.get("ctr",       0)
        row["cpc"]         = insights.get("cpc",       0)
        row["spend"]       = insights.get("spend",     0)
        row["frequency"]   = insights.get("frequency", 0)

        if insights and float(imp) > 0:
            ads_with_data += 1
        else:
            ads_zero += 1

        updated_rows.append(row)

    # Save
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(updated_rows)

    # Statistics
    print(f"\n--- Results ---")
    print(f"Total ads processed     : {len(updated_rows)}")
    print(f"Ads with delivery data  : {ads_with_data}")
    print(f"Ads with zero delivery  : {ads_zero}")
    print(f"\nSaved -> {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
