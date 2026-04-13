import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm

def prepare_dataset():
    input_csv = "data/final/final_dataset_after_manual_cleaning.csv"
    output_csv = "data/processed/creative_dataset_ready.csv"

    if not os.path.exists(input_csv):
        print(f"Error: {input_csv} not found.")
        return

    print("Step 1 — Load Dataset")
    df = pd.read_csv(input_csv)
    initial_rows = len(df)
    
    # Calculate statistics safely
    unique_brands = df['brand'].nunique() if 'brand' in df.columns else 0
    unique_ads = df['ad_id'].nunique() if 'ad_id' in df.columns else 0
    unique_paths = df['image_path'].nunique() if 'image_path' in df.columns else 0

    print(f"Total rows: {initial_rows}")
    print(f"Unique brands: {unique_brands}")
    print(f"Unique ads: {unique_ads}")
    print(f"Unique image paths: {unique_paths}\n")

    print("Step 2 — Remove Unnecessary Columns")
    cols_to_drop = ['page_name', 'image_url']
    df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True)

    print("Step 3 — Normalize Image Paths")
    # Convert backslashes to forward slashes for cross-platform compatibility
    if 'image_path' in df.columns:
        df['image_path'] = df['image_path'].apply(lambda x: Path(str(x)).as_posix() if pd.notnull(x) else x)

    print("Step 4 — Create a Unique Creative ID")
    # brand + "_" + ad_id + "_" + creative_index. 
    # Example format requests Kapiva_70136453... but formula said brand + "*" + ...
    # We will use what the prompt specifically stated as Example: "Kapiva_701364532966988_1"
    # Actually formula explicitly said: brand + "_" + ... wait, the prompt said:
    # "Formula: creative_id = brand + "_" + ad_id + "_" + creative_index" 
    # Let's strictly follow the example output format string joining:
    df['creative_id'] = df['brand'].astype(str) + "_" + df['ad_id'].astype(str) + "_" + df['creative_index'].astype(str)

    print("Step 5 — Validate Image Files")
    valid_mask = df['image_path'].apply(lambda x: pd.notnull(x) and os.path.exists(str(x)))
    df_valid = df[valid_mask].copy()
    rows_missing = initial_rows - len(df_valid)

    print("Step 6 — Remove Duplicate Creatives")
    before_dedup = len(df_valid)
    df_valid.drop_duplicates(subset=['creative_id'], inplace=True)
    rows_duplicate = before_dedup - len(df_valid)

    print("Step 7 — Reorder Columns")
    # Order: creative_id, brand, ad_id, creative_index, ad_type, ad_text, start_date, image_path
    final_cols = ['creative_id', 'brand', 'ad_id', 'creative_index', 'ad_type', 'ad_text', 'start_date', 'image_path']
    # Filter only the columns that actually exist (in case one is missing from the input)
    final_cols = [c for c in final_cols if c in df_valid.columns]
    df_final = df_valid[final_cols]

    print("Step 8 — Save Final Dataset")
    df_final.to_csv(output_csv, index=False)

    final_size = len(df_final)

    print("\nStep 9 — Print Final Summary")
    print(f"Initial rows: {initial_rows}")
    print(f"Missing images removed: {rows_missing}")
    print(f"Duplicate rows removed: {rows_duplicate}")
    print(f"Final creatives: {final_size}")

if __name__ == "__main__":
    prepare_dataset()
