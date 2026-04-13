import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def prepare_features():
    input_csv = "data/processed/creative_features_dataset.csv"
    output_csv = "data/processed/creative_features_model_ready.csv"

    if not os.path.exists(input_csv):
        print(f"Error: {input_csv} not found.")
        return

    print("Step 1 — Load Dataset")
    df = pd.read_csv(input_csv)
    initial_rows = len(df)
    
    unique_brands = df['brand'].nunique() if 'brand' in df.columns else 0
    total_cols = len(df.columns)
    
    print(f"Number of rows: {initial_rows}")
    print(f"Number of brands: {unique_brands}")
    print(f"Number of columns: {total_cols}")

    print("\nStep 2 — Remove Non-Feature Columns")
    cols_to_remove = ['image_path']
    df.drop(columns=[c for c in cols_to_remove if c in df.columns], inplace=True)

    print("Step 3 — Convert Dominant Color")
    if 'dominant_color' in df.columns:
        def hex_to_rgb(hex_str):
            hex_str = str(hex_str).lstrip('#')
            if len(hex_str) == 6:
                return tuple(int(hex_str[i:i+2], 16) for i in (0, 2, 4))
            return (0, 0, 0)
        
        rgb_df = df['dominant_color'].apply(lambda x: pd.Series(hex_to_rgb(x)))
        rgb_df.columns = ['color_r', 'color_g', 'color_b']
        df = pd.concat([df, rgb_df], axis=1)
        df.drop(columns=['dominant_color'], inplace=True)

    print("Step 4 — Ensure Boolean Columns Are Numeric")
    bool_cols = ['product_detected', 'text_top', 'text_bottom', 'product_centered']
    for col in bool_cols:
        if col in df.columns:
            # fillna first just in case
            df[col] = df[col].fillna(False).astype(int)

    print("Step 5 — Create Engineered Features")
    if 'text_char_count' in df.columns and 'image_width' in df.columns and 'image_height' in df.columns:
        area = df['image_width'] * df['image_height']
        area = area.replace(0, 1)  # avoid division by zero
        df['text_density'] = df['text_char_count'] / area
    else:
        df['text_density'] = 0.0

    if 'object_count' in df.columns and 'color_count' in df.columns:
        df['visual_complexity'] = df['object_count'] + df['color_count']
    else:
        df['visual_complexity'] = 0

    if 'text_area_ratio' in df.columns:
        df['text_heavy_ad'] = (df['text_area_ratio'] > 0.20).astype(int)
    else:
        df['text_heavy_ad'] = 0

    if 'aspect_ratio' in df.columns:
        def get_orientation(ar):
            if ar < 0.8:
                return 'portrait'
            elif ar > 1.2:
                return 'landscape'
            else:
                return 'square'
        df['image_orientation'] = df['aspect_ratio'].apply(get_orientation)

    print("Step 6 — Remove Weak Columns")
    weak_cols = ['image_width', 'image_height']
    df.drop(columns=[c for c in weak_cols if c in df.columns], inplace=True)

    print("Step 7 — Normalize Numerical Features")
    cols_to_scale = [
        'faces_count', 'person_count', 'object_count', 'text_word_count',
        'text_area_ratio', 'brightness', 'contrast', 'aspect_ratio',
        'color_count', 'saturation_mean', 'face_area_ratio', 'text_char_count',
        'text_density', 'visual_complexity'
    ]
    
    scaler = StandardScaler()
    existing_cols_to_scale = [c for c in cols_to_scale if c in df.columns]
    if existing_cols_to_scale:
        df[existing_cols_to_scale] = scaler.fit_transform(df[existing_cols_to_scale])

    print("Step 8 — Reorder Columns")
    # Base columns plus potentially created
    preferred_order = [
         'creative_id', 'brand', 'faces_count', 'person_count', 'object_count',
         'product_detected', 'text_word_count', 'text_area_ratio', 'brightness',
         'contrast', 'aspect_ratio', 'color_r', 'color_g', 'color_b', 'color_count',
         'saturation_mean', 'face_area_ratio', 'text_char_count', 'text_top',
         'text_bottom', 'product_centered', 'text_density', 'visual_complexity',
         'text_heavy_ad', 'image_orientation'
    ]
    
    # Filter preferred order to only columns that exist
    final_cols = [c for c in preferred_order if c in df.columns]
    
    # Append any columns that might have existed originally but weren't specified
    remaining = [c for c in df.columns if c not in final_cols]
    final_cols.extend(remaining)
    
    df = df[final_cols]

    print("Step 9 — Save Final Dataset")
    df.to_csv(output_csv, index=False)

    print("\nStep 10 — Print Summary")
    final_rows = len(df)
    num_features = len(df.columns)
    
    print(f"Creatives processed: {final_rows}")
    print(f"Features generated: {num_features}")
    print("\nDone! Dataset is ready for modeling.")

if __name__ == "__main__":
    prepare_features()
