import requests
import json
import csv
import os
import time
from tqdm import tqdm

# --- CONFIGURATION ---
ACCESS_TOKEN = "EAAZCplZCzdsMsBQw0Enq52aoanvD4ekRN5WsM4b6yR42qspfGfsGpN56lfRgGsiR8adU7my4hqjNysCFeZBAYdTNse8mXS04Ga3aCtqocJ163ZCNaU7oiRSZAwZBQizKuZCx7MAB8tpwL7w1bWLGXzIc9De5N8zZCzVcYxdxvMpErWYcgZAIawTvZBnAnrvdA1GyH5VOcqc4pwtzRzI98WD7mAgp592G6y5rEQZBBLM9EGZAs3LMViW8uZAhosC9fUlpP4KWcGSHZBkkBOGbw5msWy7D7DS2UZD"
AD_ACCOUNT_ID = "act_4217270125180807"
API_VERSION = "v25.0"
BASE_URL = f"https://graph.facebook.com/{API_VERSION}"
STORAGE_DIR = "images/meta_ads"
DATA_JSON = "data/raw/ads_data.json"
DATA_CSV = "data/raw/ads_dataset.csv"

# Time range for insights
TIME_RANGE = {'since': '2024-01-01', 'until': '2025-12-31'}

# Fields to request from the API
FIELDS = [
    "id",
    "name",
    "creative{image_url,thumbnail_url}",
    f"insights.time_range({json.dumps(TIME_RANGE)}){{impressions,clicks,ctr,cpc,spend,frequency,actions}}"
]

def ensure_directories():
    """Ensure the necessary directories exist."""
    if not os.path.exists(STORAGE_DIR):
        os.makedirs(STORAGE_DIR)
        print(f"Created directory: {STORAGE_DIR}")

def fetch_ads(ad_account_id, access_token):
    """Fetch all ads from the Meta Marketing API with pagination."""
    url = f"{BASE_URL}/{ad_account_id}/ads"
    params = {
        "access_token": access_token,
        "fields": ",".join(FIELDS),
        "limit": 100 # Fetch more at once
    }
    
    all_ads = []
    print("Fetching ads from Meta API...")
    
    while url:
        try:
            response = requests.get(url, params=params if "access_token" not in url else None)
            response.raise_for_status()
            data = response.json()
            
            # Step 1: Collect ads from current page
            page_ads = data.get('data', [])
            all_ads.extend(page_ads)
            
            # Step 2: Handle Pagination
            url = data.get('paging', {}).get('next')
            params = {} 
            
            print(f"Retrieved {len(all_ads)} ads so far...", end="\r")
            
        except requests.exceptions.RequestException as e:
            print(f"\nError fetching ads: {e}")
            break
            
    print(f"\nTotal ads fetched from API: {len(all_ads)}")
    return all_ads

def save_raw_data(ads, filename):
    """Save the raw API response to a JSON file."""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(ads, f, indent=4)
    print(f"Raw data saved to {filename}")

def download_image(url, ad_id, retries=3):
    """Download an image from a URL and save it locally."""
    file_path = os.path.join(STORAGE_DIR, f"{ad_id}.jpg")
    
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            with open(file_path, 'wb') as f:
                f.write(response.content)
            return file_path
        except Exception:
            if attempt < retries - 1:
                time.sleep(1) # Wait before retry
                continue
    return None

def process_ads(ads):
    """Process ads: download images where possible and prepare data for CSV."""
    dataset = []
    download_count = 0
    skip_image_count = 0
    
    print("\nProcessing ads and downloading available creatives...")
    for ad in tqdm(ads, desc="Downloading Creatives"):
        ad_id = ad.get('id')
        ad_name = ad.get('name')
        
        # Extract image URL or fallback to thumbnail
        creative = ad.get('creative', {})
        image_url = creative.get('image_url') or creative.get('thumbnail_url')
        
        image_path = ""
        if image_url:
            # Download image
            download_path = download_image(image_url, ad_id)
            if download_path:
                image_path = download_path
                download_count += 1
            else:
                skip_image_count += 1
        else:
            skip_image_count += 1
            
        # Extract insights
        insights_list = ad.get('insights', {}).get('data', [])
        insights = insights_list[0] if insights_list else {}
        
        # Build row data (using 0 as fallback for metrics)
        row = {
            "ad_id": ad_id,
            "ad_name": ad_name,
            "image_path": image_path,
            "impressions": insights.get('impressions', 0),
            "clicks": insights.get('clicks', 0),
            "ctr": insights.get('ctr', 0),
            "cpc": insights.get('cpc', 0),
            "spend": insights.get('spend', 0),
            "frequency": insights.get('frequency', 0)
        }
        dataset.append(row)
        
    print(f"Images/Thumbnails downloaded: {download_count}")
    print(f"Ads without images: {skip_image_count}")
    return dataset

def save_to_csv(dataset, filename):
    """Save the processed dataset to a CSV file."""
    if not dataset:
        print("No data to save to CSV.")
        return
        
    keys = dataset[0].keys()
    with open(filename, 'w', newline='', encoding='utf-8') as f:
        dict_writer = csv.DictWriter(f, fieldnames=keys)
        dict_writer.writeheader()
        dict_writer.writerows(dataset)
        
    print(f"Dataset saved to {filename} ({len(dataset)} rows written)")

def main():
    # Setup
    ensure_directories()
    
    # Validation check for inputs
    if ACCESS_TOKEN == "your_meta_access_token" or AD_ACCOUNT_ID == "act_xxxxxxxxx":
        print("WARNING: Please update ACCESS_TOKEN and AD_ACCOUNT_ID in the script.")
        # Proceeding anyway as this is a code creation task, not a run task for me
    
    # 1. Fetch Ads
    all_ads_data = fetch_ads(AD_ACCOUNT_ID, ACCESS_TOKEN)
    
    if not all_ads_data:
        print("No ads found or error occurred.")
        return
        
    # 2. Save Raw JSON
    save_raw_data(all_ads_data, DATA_JSON)
    
    # 3. Process and Download
    processed_data = process_ads(all_ads_data)
    
    # 4. Save to CSV
    save_to_csv(processed_data, DATA_CSV)
    
    print("\nExtraction pipeline complete.")

if __name__ == "__main__":
    main()
