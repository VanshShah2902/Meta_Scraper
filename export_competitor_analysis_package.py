import os
import shutil
import pandas as pd
from datetime import datetime

EXPORT_DIR = "competitor_analysis_export"
REQUIRED_FILES = [
    "competitor_features_with_clusters.csv",
    "layout_clusters.csv",
    "cluster_summary.csv",
    "cluster_descriptions.csv",
    "layout_model.pkl"
]
OPTIONAL_FILES = [
    "layout_clusters_visualization.png"
]

def main():
    print("="*60)
    print("  Competitor Analysis Export Utility")
    print("="*60)

    # STEP 1 — Create Export Folder
    if os.path.exists(EXPORT_DIR):
        shutil.rmtree(EXPORT_DIR)
    os.makedirs(EXPORT_DIR)
    print(f"Created export folder: {EXPORT_DIR}/")

    # STEP 3 — Verify Required Files
    missing_files = []
    for f in REQUIRED_FILES:
        if not os.path.exists(f):
            missing_files.append(f)
    
    if missing_files:
        for f in missing_files:
            print(f"[ERROR] Missing required file: {f}")
        return

    # STEP 4 — Copy Files
    included_files = []
    for f in REQUIRED_FILES:
        shutil.copy2(f, os.path.join(EXPORT_DIR, f))
        included_files.append(f)
    
    for f in OPTIONAL_FILES:
        if os.path.exists(f):
            shutil.copy2(f, os.path.join(EXPORT_DIR, f))
            included_files.append(f)

    # STEP 5 — Validate Dataset Size
    try:
        df = pd.read_csv(os.path.join(EXPORT_DIR, "competitor_features_with_clusters.csv"))
        row_count = len(df)
        cluster_count = df['layout_cluster'].nunique() if 'layout_cluster' in df.columns else 0
        
        print(f"\nDataset rows: {row_count}")
        print(f"Detected layout clusters: {cluster_count}")
    except Exception as e:
        print(f"[WARNING] Could not validate dataset size: {e}")
        row_count = "Unknown"
        cluster_count = "Unknown"

    # STEP 6 — Generate Export Summary
    summary_path = os.path.join(EXPORT_DIR, "export_summary.txt")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    with open(summary_path, "w") as f:
        f.write("## Creative Intelligence Export\n\n")
        f.write(f"Export Timestamp: {timestamp}\n")
        f.write(f"Total competitor ads: {row_count}\n")
        f.write(f"Layout clusters detected: {cluster_count}\n\n")
        f.write("Included files:\n")
        for file in included_files:
            f.write(f"- {file}\n")
    
    print(f"Summary generated -> {summary_path}")

    # STEP 7 — Final Confirmation
    print("\n" + "="*60)
    print("Export package created successfully.")
    print(f"Location: {os.path.abspath(EXPORT_DIR)}")
    print("="*60)

if __name__ == "__main__":
    main()
