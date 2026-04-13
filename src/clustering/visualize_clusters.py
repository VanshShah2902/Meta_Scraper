import pandas as pd
import cv2
import matplotlib.pyplot as plt
import os

df = pd.read_csv("data/processed/creative_clusters_refined.csv")
paths = pd.read_csv("data/processed/creative_features_dataset.csv")[['creative_id', 'image_path']]
df = df.merge(paths, on='creative_id', how='left')

os.makedirs("images/cluster_previews", exist_ok=True)

for cluster in sorted(df["cluster_id"].unique()):
    cluster_df = df[df["cluster_id"] == cluster]
    samples = cluster_df.sample(min(6, len(cluster_df)), random_state=1)

    fig, axes = plt.subplots(1, 6, figsize=(18, 4))
    fig.suptitle(f"Cluster {cluster}  ({len(cluster_df)} creatives)", fontsize=14)

    for i in range(6):
        ax = axes[i]
        ax.axis("off")
        if i < len(samples):
            path = samples.iloc[i]["image_path"]
            img = cv2.imread(str(path))
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                ax.imshow(img)
                brand = samples.iloc[i]["brand"]
                ax.set_title(brand, fontsize=8)

    plt.tight_layout()
    out_path = f"images/cluster_previews/cluster_{cluster}_preview.png"
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

print("\nAll cluster previews saved to: cluster_previews/")
