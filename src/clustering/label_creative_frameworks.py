import pandas as pd
import numpy as np

input_csv = "data/processed/creative_clusters_refined.csv"
output_csv = "data/final/kapiva_creative_framework_dataset.csv"

print("Step 1 — Load Dataset")
df = pd.read_csv(input_csv)
print(f"Total rows: {len(df)}")
print(f"Unique cluster IDs: {sorted(df['cluster_id'].unique())}")

print("\nStep 2 — Remove Outlier Cluster (cluster_id == 7)")
df = df[df['cluster_id'] != 7].copy()
print(f"Rows after outlier removal: {len(df)}")

print("\nStep 3 — Create Framework Mapping")
framework_map = {
    0: 'product_showcase',
    1: 'benefit_education',
    2: 'ingredient_highlight',
    3: 'problem_solution',
    4: 'lifestyle_performance',
    5: 'promotional_offer',
    6: 'testimonial_human'
}
df['creative_framework'] = df['cluster_id'].map(framework_map)

print("\nStep 4 — Create Strategy Type Column")
strategy_map = {
    'product_showcase':       'conversion',
    'benefit_education':      'education',
    'ingredient_highlight':   'credibility',
    'problem_solution':       'education',
    'lifestyle_performance':  'awareness',
    'promotional_offer':      'conversion',
    'testimonial_human':      'trust'
}
df['creative_type'] = df['creative_framework'].map(strategy_map)

print("\nStep 5 — Framework Distribution")
print("\ncreative_framework counts:")
print(df['creative_framework'].value_counts().to_string())
print("\ncreative_type counts:")
print(df['creative_type'].value_counts().to_string())

print("\nStep 6 — Merge image_path and Save")
# Merge image_path back from the original features dataset
try:
    paths_df = pd.read_csv("data/processed/creative_features_dataset.csv")[['creative_id', 'image_path']]
    df = df.merge(paths_df, on='creative_id', how='left')
except FileNotFoundError:
    print("Warning: creative_features_dataset.csv not found — image_path will be missing.")

# Reorder: lead with key identity/label columns
lead_cols = ['creative_id', 'brand', 'cluster_id', 'creative_framework', 'creative_type']
remaining = [c for c in df.columns if c not in lead_cols]
df = df[lead_cols + remaining]

df.to_csv(output_csv, index=False)
print(f"\nSaved: {output_csv}")

print("\nStep 7 — Summary")
print(f"Creatives after outlier removal: {len(df)}")
print(f"Frameworks detected: {df['creative_framework'].nunique()}")
print("\nCreative type distribution:")
print(df['creative_type'].value_counts().to_string())
