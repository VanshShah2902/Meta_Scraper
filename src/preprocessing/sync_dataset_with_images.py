import os
import pandas as pd

def sync_dataset():
    input_csv = "data/raw/competitor_ads_dataset.csv"
    output_csv = "data/final/final_dataset_after_manual_cleaning.csv"

    if not os.path.exists(input_csv):
        print(f"Error: Could not find {input_csv}.")
        return

    print("Loading dataset...")
    df = pd.read_csv(input_csv)
    original_rows = len(df)

    if 'image_path' not in df.columns:
        print("Error: 'image_path' column not found in the dataset.")
        return

    print("Filtering rows based on existing images...")
    # Keep only rows where image exists
    df_filtered = df[df['image_path'].apply(lambda x: pd.notnull(x) and os.path.exists(str(x)))]
    
    # Reset index after filtering
    df_filtered = df_filtered.reset_index(drop=True)
    
    final_rows = len(df_filtered)
    removed_rows = original_rows - final_rows

    print("Saving cleaned dataset...")
    df_filtered.to_csv(output_csv, index=False)

    print("\n--- Summary ---")
    print(f"Original rows: {original_rows}")
    print(f"Removed rows: {removed_rows}")
    print(f"Final rows: {final_rows}")
    print("\nDone! Dataset successfully updated.")

if __name__ == "__main__":
    sync_dataset()
