# Kapiva Creative Research & Strategy Project

## Project Structure

- `data/`: All project datasets categorized by stage.
  - `raw/`: Initial data scraped from APIs (e.g., `ads_data.json`).
  - `processed/`: Intermediate cleaned and feature-engineered datasets.
  - `final/`: Production-ready datasets with creative frameworks and labels.
- `images/`: Ad creative image assets.
  - `competitor_ads/`: Scraped images from competitors.
  - `meta_ads/`: Images from our own Meta ad accounts.
  - `cluster_previews/`: Visual summaries of identified creative clusters.
- `src/`: Modular source code for the machine learning pipeline.
  - `scraping/`: Scripts for data collection from Meta and competitors.
  - `preprocessing/`: Data cleaning, deduplication, and normalization.
  - `features/`: Visual and textual feature extraction using YOLOv8, CV2, and EasyOCR.
  - `clustering/`: Unsupervised learning to discover creative patterns.
  - `analysis/`: Diagnostics and deep-dive inspection tools.
- `models/`: Pre-trained model weights (e.g., `yolov8n.pt`).
- `reports/`: Visualization reports and diagnostic outputs.
  - `clustering/`: Elbow curves and PCA visualizations.
  - `diagnostics/`: Pipeline health and data distributions.
- `experiments/`: Research notebooks and experimental scripts.
- `notebooks/`: Jupyter notebooks for data exploration.

## How to Run

Run all scripts from the **project root** directory.

Example:
```bash
python src/clustering/label_creative_frameworks.py
```
