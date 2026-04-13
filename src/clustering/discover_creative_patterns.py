import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import warnings

warnings.filterwarnings('ignore')

def discover_patterns():
    input_csv = "creative_features_model_ready_encoded.csv"
    output_csv = "creative_clusters.csv"
    summary_csv = "cluster_summary.csv"
    vis_file = "cluster_visualization.png"

    if not os.path.exists(input_csv):
        print(f"Error: {input_csv} not found.")
        return

    print("Step 1 — Load Dataset")
    df = pd.read_csv(input_csv)
    
    # Separate identifier columns
    id_cols = ['creative_id', 'brand']
    identifiers = df[id_cols]
    
    # Feature columns (everything else)
    feature_cols = [col for col in df.columns if col not in id_cols]
    features = df[feature_cols]

    print("\nStep 2 — Standardize Features")
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    print("\nStep 3 — Determine Optimal Cluster Count (K=2 to 12)")
    k_values = range(2, 13)
    inertias = []
    silhouette_scores = []
    
    # Best score tracking
    best_k = 2
    best_score = -1

    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(scaled_features)
        
        inertia = kmeans.inertia_
        score = silhouette_score(scaled_features, labels)
        
        inertias.append(inertia)
        silhouette_scores.append(score)
        
        if score > best_score:
            best_score = score
            best_k = k

    print(f"Optimal cluster count found: K = {best_k} (Silhouette Score: {best_score:.4f})")

    # Plot Elbow Curve
    plt.figure(figsize=(10, 5))
    plt.plot(k_values, inertias, marker='o', linestyle='--')
    plt.title('Elbow Curve for KMeans')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Inertia')
    plt.grid(True)
    plt.savefig('elbow_curve.png')
    plt.close()

    print("\nStep 4 — Run Final Clustering")
    final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    cluster_labels = final_kmeans.fit_predict(scaled_features)
    
    df['cluster_id'] = cluster_labels

    print("Step 5 — Save Clustered Dataset")
    # Reorder columns explicitly: creative_id, brand, cluster_id, *features
    cols = ['creative_id', 'brand', 'cluster_id'] + feature_cols
    df = df[cols]
    df.to_csv(output_csv, index=False)

    print("Step 6 — Generate Cluster Summary")
    # Using df so we access raw unscaled values for readability, except feature sets
    
    summary_data = []
    for c_id in sorted(df['cluster_id'].unique()):
        c_layer = df[df['cluster_id'] == c_id]
        
        summary_data.append({
            'cluster_id': c_id,
            'size': len(c_layer),
            'mean_text_area_ratio': round(c_layer['text_area_ratio'].mean(), 4) if 'text_area_ratio' in c_layer else 0,
            'mean_object_count': round(c_layer['object_count'].mean(), 2) if 'object_count' in c_layer else 0,
            'mean_color_count': round(c_layer['color_count'].mean(), 2) if 'color_count' in c_layer else 0,
            'mean_brightness': round(c_layer['brightness'].mean(), 4) if 'brightness' in c_layer else 0,
            'mean_visual_complexity': round(c_layer['visual_complexity'].mean(), 2) if 'visual_complexity' in c_layer else 0
        })
        
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv(summary_csv, index=False)

    print("Step 7 — Cluster Visualization")
    pca = PCA(n_components=2)
    pca_features = pca.fit_transform(scaled_features)
    
    df_pca = pd.DataFrame(pca_features, columns=['PCA1', 'PCA2'])
    df_pca['cluster_id'] = cluster_labels
    
    plt.figure(figsize=(12, 8))
    sns.scatterplot(data=df_pca, x='PCA1', y='PCA2', hue='cluster_id', palette='tab10', s=60, alpha=0.8)
    plt.title('Creative Clusters (PCA 2D Projection)')
    plt.savefig(vis_file)
    plt.close()

    print("\nStep 8 — Sample Creatives Per Cluster")
    # Try to load image path from creative_dataset_ready.csv to help manual inspection
    # Or just print what we have (ID only). Wait, prompt requested: print creative_id and image_path
    
    # We need to map `image_path` back from `creative_dataset_ready.csv` 
    # since it was dropped in `creative_features_model_ready.csv`. Let's merge it:
    
    original_dataset = "creative_features_dataset.csv"
    if os.path.exists(original_dataset):
        df_orig = pd.read_csv(original_dataset)[['creative_id', 'image_path']]
        df_for_sample = pd.merge(df, df_orig, on='creative_id', how='left')
    else:
        df_for_sample = df.copy()
        df_for_sample['image_path'] = "N/A" # fallback

    for c_id in sorted(df_for_sample['cluster_id'].unique()):
        print(f"\n--- Cluster {c_id} Samples ---")
        c_layer = df_for_sample[df_for_sample['cluster_id'] == c_id]
        
        # sample up to 10
        sample_size = min(10, len(c_layer))
        samples = c_layer.sample(sample_size, random_state=42)
        
        for _, r in samples.iterrows():
            path_str = r.get('image_path', "N/A")
            print(f"ID: {r['creative_id']} | Path: {path_str}")

    print("\nStep 9 — Print Output Structure Summary")
    print(f"Outputs generated:")
    print(f"- {output_csv}")
    print(f"- {summary_csv}")
    print(f"- {vis_file}")

if __name__ == "__main__":
    discover_patterns()
