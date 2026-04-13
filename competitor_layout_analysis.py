"""
competitor_layout_analysis.py
─────────────────────────────────────────────────────────────────────────────
Competitor Creative Layout Analysis Pipeline
─────────────────────────────────────────────────────────────────────────────
Performs KMeans clustering on competitor ad creative features to discover
layout archetypes (e.g., "bright product-focused", "text-heavy promotional").

Outputs:
    competitor_features.csv     ← Input dataset enriched with layout_cluster
    layout_clusters.csv         ← image_path → layout_cluster mapping
    cluster_summary.csv         ← Per-cluster aggregated statistics
    cluster_descriptions.csv    ← Human-readable cluster descriptions
    layout_model.pkl            ← Serialised KMeans model for inference
    cluster_visualizations.png  ← 3-panel visualisation chart

Usage:
    python competitor_layout_analysis.py
"""

import os
import sys
import warnings

import joblib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
INPUT_CSV         = "competitor_features.csv"
OUTPUT_CLUSTERS   = "layout_clusters.csv"
OUTPUT_SUMMARY    = "cluster_summary.csv"
OUTPUT_DESC       = "cluster_descriptions.csv"
OUTPUT_MODEL      = "layout_model.pkl"
OUTPUT_VIS        = "layout_clusters_visualization.png"
ENRICHED_CSV      = "competitor_features_with_clusters.csv"   # enriched with cluster col
N_CLUSTERS        = 6
RANDOM_STATE      = 42

# Column alias map: {expected_col: [possible_alt_names_in_dataset]}
COLUMN_ALIASES: dict[str, list[str]] = {
    "brightness":     ["brightness"],
    "contrast":       ["contrast"],
    "dominant_r":     ["dominant_r", "color_r", "dom_r"],
    "dominant_g":     ["dominant_g", "color_g", "dom_g"],
    "dominant_b":     ["dominant_b", "color_b", "dom_b"],
    "color_variance": ["color_variance", "color_count", "saturation_mean", "saturation"],
    "ocr_text_length":["ocr_text_length", "text_area_ratio", "text_word_count", "text_length"],
    "center_object":  ["center_object", "product_centered", "object_centered"],
}


# ─────────────────────────────────────────────────────────────────────────────
# UTILITY: resolve aliases
# ─────────────────────────────────────────────────────────────────────────────
def resolve_column(df: pd.DataFrame, canonical: str, aliases: list[str]) -> str | None:
    """Return the first matching column name found in df from the alias list."""
    for alias in aliases:
        if alias in df.columns:
            return alias
    return None


def build_column_map(df: pd.DataFrame) -> dict[str, str]:
    """
    Build a mapping {canonical_name: actual_column_in_df} using COLUMN_ALIASES.
    Missing columns are filled with 0 and a warning is printed.
    """
    col_map: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        found = resolve_column(df, canonical, aliases)
        if found:
            col_map[canonical] = found
        else:
            print(f"  [WARN] Column '{canonical}' not found. Will default to 0.")
    return col_map


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load Dataset
# ─────────────────────────────────────────────────────────────────────────────
def step1_load(path: str) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("STEP 1 — Load Dataset")
    print("=" * 60)

    if not os.path.exists(path):
        print(f"[ERROR] File not found: {path}")
        sys.exit(1)

    df = pd.read_csv(path)
    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns)}")
    print(f"Preview columns: {list(df.columns[:10])}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Feature Preparation
# ─────────────────────────────────────────────────────────────────────────────
def step2_prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, dict]:
    print("\n" + "=" * 60)
    print("STEP 2 — Feature Preparation")
    print("=" * 60)

    col_map = build_column_map(df)

    X_layout = pd.DataFrame(index=df.index)
    for canonical, actual in col_map.items():
        X_layout[canonical] = pd.to_numeric(df[actual], errors="coerce").fillna(0)

    # Fill any missing canonical columns with 0
    for canonical in COLUMN_ALIASES:
        if canonical not in X_layout.columns:
            X_layout[canonical] = 0

    print(f"Features selected : {list(X_layout.columns)}")
    print(f"Feature matrix shape: {X_layout.shape}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_layout)
    print("Features standardised with StandardScaler.")

    return X_layout, X_scaled, col_map


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — KMeans Clustering
# ─────────────────────────────────────────────────────────────────────────────
def step3_cluster(df: pd.DataFrame, X_scaled: np.ndarray) -> tuple[pd.DataFrame, KMeans]:
    print("\n" + "=" * 60)
    print("STEP 3 — Layout Clustering (KMeans, K=6)")
    print("=" * 60)

    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    df = df.copy()
    df["layout_cluster"] = labels

    # Save cluster assignment file
    cluster_df = df[["image_path", "layout_cluster"]] if "image_path" in df.columns else df[["layout_cluster"]]
    cluster_df.to_csv(OUTPUT_CLUSTERS, index=False)
    print(f"Cluster assignments saved -> {OUTPUT_CLUSTERS}")

    print("\nCluster sizes:")
    for cid, cnt in sorted(df["layout_cluster"].value_counts().sort_index().items()):
        print(f"  Cluster {cid}: {cnt:,} ads")

    return df, kmeans


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Cluster Summary Statistics
# ─────────────────────────────────────────────────────────────────────────────
def step4_summary(df: pd.DataFrame, col_map: dict) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("STEP 4 — Cluster Summary Statistics")
    print("=" * 60)

    def safe_col(canonical: str) -> str:
        """Return original column name from the df (already mapped)."""
        return canonical  # We already renamed to canonical in X_layout; however df retains originals

    # Helper to resolve to actual df column
    def get(canonical: str) -> pd.Series | float:
        actual = col_map.get(canonical)
        if actual and actual in df.columns:
            return pd.to_numeric(df[actual], errors="coerce")
        return pd.Series(0, index=df.index)

    summary_rows = []
    for cid in sorted(df["layout_cluster"].unique()):
        mask = df["layout_cluster"] == cid
        sub = df[mask]

        br = get("brightness")[mask]
        ct = get("contrast")[mask]
        dr = get("dominant_r")[mask]
        dg = get("dominant_g")[mask]
        db = get("dominant_b")[mask]
        tx = get("ocr_text_length")[mask]

        summary_rows.append({
            "cluster":              cid,
            "ads_count":            len(sub),
            "avg_brightness":       round(br.mean(), 4),
            "avg_contrast":         round(ct.mean(), 4),
            "avg_color_intensity":  round((dr + dg + db).mean(), 2),
            "avg_text_density":     round(tx.mean(), 4),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)
    print(summary_df.to_string(index=False))
    print(f"\nSummary saved -> {OUTPUT_SUMMARY}")
    return summary_df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Automatic Cluster Descriptions
# ─────────────────────────────────────────────────────────────────────────────
def step5_describe(summary_df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("STEP 5 — Cluster Descriptions")
    print("=" * 60)

    # Thresholds for low / medium / high (using median of the cluster-mean values)
    br_med  = summary_df["avg_brightness"].median()
    ct_med  = summary_df["avg_contrast"].median()
    tx_med  = summary_df["avg_text_density"].median()
    ci_med  = summary_df["avg_color_intensity"].median()

    def describe(row: pd.Series) -> str:
        br_high  = row["avg_brightness"]    > br_med
        ct_high  = row["avg_contrast"]      > ct_med
        tx_high  = row["avg_text_density"]  > tx_med
        ci_high  = row["avg_color_intensity"] > ci_med

        if br_high and not tx_high:
            return "Bright product-focused creatives with minimal text"
        elif tx_high and br_high:
            return "Bright text-heavy promotional creatives"
        elif tx_high and not br_high:
            return "Darker text-heavy promotional or educational creatives"
        elif not br_high and ct_high:
            return "High-contrast lifestyle creatives with multiple visual elements"
        elif ci_high and not tx_high:
            return "Vivid colour-rich creatives with clean layout"
        else:
            return "Minimal, low-key creatives with neutral palette"

    desc_rows = []
    for _, row in summary_df.iterrows():
        description = describe(row)
        print(f"  Cluster {int(row['cluster'])}: {description}")
        desc_rows.append({"cluster": int(row["cluster"]), "description": description})

    desc_df = pd.DataFrame(desc_rows)
    desc_df.to_csv(OUTPUT_DESC, index=False)
    print(f"\nDescriptions saved -> {OUTPUT_DESC}")
    return desc_df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Export Enriched Feature Dataset
# ─────────────────────────────────────────────────────────────────────────────
def step6_export(df: pd.DataFrame, col_map: dict):
    print("\n" + "=" * 60)
    print("STEP 6 — Export Enriched Dataset")
    print("=" * 60)

    # Build ordered column list
    base_cols = []
    if "image_path" in df.columns:
        base_cols.append("image_path")

    for canonical, actual in col_map.items():
        if actual in df.columns and actual not in base_cols:
            base_cols.append(actual)

    # Append any remaining original columns (not aliased but present)
    extra = [c for c in df.columns if c not in base_cols and c not in ("layout_cluster",)]
    final_cols = base_cols + extra + ["layout_cluster"]
    final_cols = [c for c in final_cols if c in df.columns]

    df[final_cols].to_csv(ENRICHED_CSV, index=False)
    print(f"Enriched dataset saved -> {ENRICHED_CSV}  ({len(df):,} rows, {len(final_cols)} columns)")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — Save Clustering Model
# ─────────────────────────────────────────────────────────────────────────────
def step7_save_model(kmeans: KMeans):
    print("\n" + "=" * 60)
    print("STEP 7 — Save Clustering Model")
    print("=" * 60)

    joblib.dump(kmeans, OUTPUT_MODEL)
    print(f"KMeans model saved -> {OUTPUT_MODEL}")
    print("  Load with: kmeans = joblib.load('layout_model.pkl')")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — Visualisation
# ─────────────────────────────────────────────────────────────────────────────
def step8_visualise(summary_df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("STEP 8 — Visualisation")
    print("=" * 60)

    clusters = summary_df["cluster"].astype(str)
    palette  = sns.color_palette("tab10", n_colors=len(summary_df))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Competitor Creative Layout Cluster Analysis", fontsize=14, fontweight="bold")

    # Panel 1 — Cluster Distribution
    ax1 = axes[0]
    bars = ax1.bar(clusters, summary_df["ads_count"], color=palette)
    ax1.set_title("Cluster Distribution (Ad Count)")
    ax1.set_xlabel("Layout Cluster")
    ax1.set_ylabel("Number of Ads")
    ax1.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    for bar, val in zip(bars, summary_df["ads_count"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 str(int(val)), ha="center", va="bottom", fontsize=9)
    ax1.grid(axis="y", alpha=0.4)

    # Panel 2 — Average Brightness
    ax2 = axes[1]
    ax2.bar(clusters, summary_df["avg_brightness"], color=palette)
    ax2.set_title("Average Brightness per Cluster")
    ax2.set_xlabel("Layout Cluster")
    ax2.set_ylabel("Avg Brightness (0–1)")
    ax2.set_ylim(0, 1)
    ax2.grid(axis="y", alpha=0.4)

    # Panel 3 — Average Colour Intensity
    ax3 = axes[2]
    ax3.bar(clusters, summary_df["avg_color_intensity"], color=palette)
    ax3.set_title("Average Colour Intensity per Cluster")
    ax3.set_xlabel("Layout Cluster")
    ax3.set_ylabel("Avg RGB Sum (0–765)")
    ax3.grid(axis="y", alpha=0.4)

    plt.tight_layout()
    plt.savefig(OUTPUT_VIS, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"Visualisation saved -> {OUTPUT_VIS}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 9 — Final Summary
# ─────────────────────────────────────────────────────────────────────────────
def step9_summary(df: pd.DataFrame, desc_df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE — Output Summary")
    print("=" * 60)

    outputs = [
        (ENRICHED_CSV,      "Enriched dataset with layout_cluster"),
        (OUTPUT_CLUSTERS,   "image_path -> layout_cluster mapping"),
        (OUTPUT_SUMMARY,    "Per-cluster statistics"),
        (OUTPUT_DESC,       "Human-readable cluster descriptions"),
        (OUTPUT_MODEL,      "Serialised KMeans model (joblib)"),
        (OUTPUT_VIS,        "Cluster visualisation chart"),
    ]
    for path, label in outputs:
        size = os.path.getsize(path) / 1024 if os.path.exists(path) else 0
        print(f"  {path:<35}  {label} ({size:.1f} KB)")

    print(f"\nTotal creatives analysed : {len(df):,}")
    print(f"Layout clusters found    : {N_CLUSTERS}")
    print("\nCluster -> Description:")
    for _, row in desc_df.iterrows():
        print(f"  [{int(row['cluster'])}] {row['description']}")

    print("\nNEXT STEP:")
    print("  Feed layout_clusters.csv into your CTR performance model.")
    print("  Example insight: 'Bright product-centered creatives -> highest CTR potential'")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Competitor Creative Layout Analysis Pipeline")
    print("=" * 60)

    df                       = step1_load(INPUT_CSV)
    X_layout, X_scaled, col_map = step2_prepare(df)
    df, kmeans               = step3_cluster(df, X_scaled)
    summary_df               = step4_summary(df, col_map)
    desc_df                  = step5_describe(summary_df)
    step6_export(df, col_map)
    step7_save_model(kmeans)
    step8_visualise(summary_df)
    step9_summary(df, desc_df)


if __name__ == "__main__":
    main()
