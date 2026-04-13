import pandas as pd

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
INPUT_CSV  = "ads_dataset_with_metrics.csv"
OUTPUT_CSV = "ads_dataset_filtered.csv"

NUMERIC_COLS = ["impressions", "clicks", "ctr", "cpc", "spend", "frequency"]

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    # 1. Load dataset
    df = pd.read_csv(INPUT_CSV)
    total_before = len(df)
    print(f"Total ads: {total_before}")

    # 2. Safely coerce numeric columns (turns blanks/strings into NaN -> 0)
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # 3. Filter: keep rows where BOTH impressions > 0 AND spend > 0
    df_filtered = df[(df["impressions"] > 0) & (df["spend"] > 0)].reset_index(drop=True)

    removed   = total_before - len(df_filtered)
    remaining = len(df_filtered)

    print(f"Removed ads with no delivery: {removed}")
    print(f"Remaining ads: {remaining}")

    # 4. Save
    df_filtered.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved filtered dataset -> {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
