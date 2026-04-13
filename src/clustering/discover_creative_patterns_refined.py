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

def discover_refined_patterns():
    input_csv = "data/processed/creative_features_model_ready_encoded.csv"
    output_csv = "data/processed/creative_clusters_refined.csv"
    summary_csv = "data/processed/cluster_summary_refined.csv"
    elbow_file = "reports/clustering/elbow_curve_refined.png"
    vis_file = "reports/clustering/cluster_visualization_refined.png"

    if not os.path.exists(input_csv):
        print(f"Error: {input_csv} not found.")
        return

    print("Step 1 — Load Dataset")
    df = pd.read_csv(input_csv)
    id_cols = ['creative_id', 'brand']

    print("Step 2 — Remove Biasing Features")
    bias_cols = ['color_r', 'color_g', 'color_b', 'text_word_count', 'text_char_count']

    print("Step 3 — Define Feature Set for Clustering")
    clustering_features = [
        'faces_count', 'person_count', 'object_count', 'product_detected',
        'text_area_ratio', 'brightness', 'contrast', 'aspect_ratio',
        'color_count', 'saturation_mean', 'face_area_ratio', 'text_density',
        'visual_complexity', 'text_heavy_ad', 'image_orientation_encoded',
        'product_centered', 'text_top', 'text_bottom'
    ]

    # Only keep features that actually exist in the dataset
    clustering_features = [f for f in clustering_features if f in df.columns]
    features = df[clustering_features]

    print("Step 4 — Standardize Features")
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    print("\nStep 5 — Determine Optimal Cluster Count (K=3 to 8)")
    k_values = range(3, 9)
    inertias = []
    silhouette_scores = []
    best_k = 3
    best_score = -1

    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(scaled_features)
        inertia = kmeans.inertia_
        score = silhouette_score(scaled_features, labels)
        inertias.append(inertia)
        silhouette_scores.append(score)
        print(f"  K={k} -> Inertia: {inertia:.1f}, Silhouette: {score:.4f}")

        if score > best_score:
            best_score = score
            best_k = k

    print(f"\nOptimal K = {best_k}  |  Best Silhouette Score = {best_score:.4f}")

    # Plot elbow curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(k_values, inertias, marker='o', linestyle='--', color='steelblue')
    ax1.set_title('Elbow Curve (Inertia)')
    ax1.set_xlabel('K')
    ax1.set_ylabel('Inertia')
    ax1.grid(True)

    ax2.plot(k_values, silhouette_scores, marker='o', linestyle='--', color='darkorange')
    ax2.set_title('Silhouette Scores')
    ax2.set_xlabel('K')
    ax2.set_ylabel('Silhouette Score')
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(elbow_file)
    plt.close()
    print(f"Elbow curve saved to {elbow_file}")

    print("\nStep 6 — Run KMeans Clustering")
    final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    cluster_labels = final_kmeans.fit_predict(scaled_features)
    df['cluster_id'] = cluster_labels

    print("Step 7 — Save Clustered Dataset")
    final_cols = ['creative_id', 'brand', 'cluster_id'] + clustering_features
    df_out = df[[c for c in final_cols if c in df.columns]]
    df_out.to_csv(output_csv, index=False)
    print(f"Saved to {output_csv}")

    print("\nStep 8 — Generate Cluster Summary")
    summary_rows = []
    for c_id in sorted(df['cluster_id'].unique()):
        cdf = df[df['cluster_id'] == c_id]
        summary_rows.append({
            'cluster_id': c_id,
            'size': len(cdf),
            'mean_text_area_ratio': round(cdf['text_area_ratio'].mean(), 4) if 'text_area_ratio' in cdf else 0,
            'mean_object_count': round(cdf['object_count'].mean(), 4) if 'object_count' in cdf else 0,
            'mean_color_count': round(cdf['color_count'].mean(), 4) if 'color_count' in cdf else 0,
            'mean_brightness': round(cdf['brightness'].mean(), 4) if 'brightness' in cdf else 0,
            'mean_visual_complexity': round(cdf['visual_complexity'].mean(), 4) if 'visual_complexity' in cdf else 0,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(summary_csv, index=False)
    print(f"Cluster summary saved to {summary_csv}")
    print(summary_df.to_string(index=False))

    print("\nStep 9 — Brand Distribution Check")
    brand_dist = df.groupby('cluster_id')['brand'].value_counts()
    print(brand_dist.to_string())

    print("\nStep 10 — PCA Visualization")
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(scaled_features)
    df_pca = pd.DataFrame(pca_result, columns=['PCA1', 'PCA2'])
    df_pca['cluster_id'] = cluster_labels
    df_pca['brand'] = df['brand'].values

    plt.figure(figsize=(12, 8))
    sns.scatterplot(data=df_pca, x='PCA1', y='PCA2', hue='cluster_id',
                    palette='tab10', s=60, alpha=0.8)
    plt.title(f'Refined Creative Clusters (PCA 2D) — K={best_k}')
    plt.savefig(vis_file, bbox_inches='tight')
    plt.close()
    print(f"Visualization saved to {vis_file}")

    print("\nStep 11 — Print Diagnostics")
    print("\nCluster sizes:")
    for c_id, size in df['cluster_id'].value_counts().sort_index().items():
        print(f"  {c_id} -> {size}")

    print(f"\nSilhouette score: {best_score:.4f}")

    print("\nBrand distribution per cluster:")
    print(brand_dist.to_string())

    print("\nStep 12 — Output Files")
    print(f"  {output_csv}")
    print(f"  {summary_csv}")
    print(f"  {vis_file}")
    print(f"  {elbow_file}")

if __name__ == "__main__":
    discover_refined_patterns()
