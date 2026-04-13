import pandas as pd
import numpy as np

def encode_orientation():
    input_csv = "data/processed/creative_features_model_ready.csv"
    output_csv = "data/processed/creative_features_model_ready_encoded.csv"

    print("Step 1 — Load Dataset")
    try:
        df = pd.read_csv(input_csv)
    except FileNotFoundError:
        print(f"Error: File {input_csv} not found.")
        return

    print(f"Number of rows: {len(df)}")
    print(f"Number of columns: {len(df.columns)}")

    print("\nStep 2 — Verify Orientation Values")
    if 'image_orientation' not in df.columns:
        print("Error: 'image_orientation' column not found in dataset.")
        return

    unique_vals = df['image_orientation'].unique()
    print(f"Unique orientation values found: {list(unique_vals)}")

    print("\nStep 3 — Encode Orientation")
    # Map dictionary
    orientation_mapping = {
        'portrait': 0,
        'square': 1,
        'landscape': 2
    }

    # Apply mapping
    df['image_orientation_encoded'] = df['image_orientation'].map(orientation_mapping)

    # Fill any missing mappings with a default (e.g., square/1) if needed, though they shouldn't exist.
    df['image_orientation_encoded'] = df['image_orientation_encoded'].fillna(1).astype(int)

    print("Step 4 — Remove Original Column")
    df.drop(columns=['image_orientation'], inplace=True)

    print("Step 5 — Reorder Columns")
    # Ensure image_orientation_encoded is the very last column
    cols = list(df.columns)
    cols.remove('image_orientation_encoded')
    cols.append('image_orientation_encoded')
    df = df[cols]

    print("Step 6 — Save Updated Dataset")
    df.to_csv(output_csv, index=False)

    print("\nStep 7 — Print Summary")
    print(f"Rows processed: {len(df)}")
    unique_encoded = list(df['image_orientation_encoded'].unique())
    print(f"Orientation values encoded: {unique_encoded}")

if __name__ == "__main__":
    encode_orientation()
