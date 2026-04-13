import os
import time
import json
import requests
import pandas as pd
from tqdm import tqdm
from playwright.sync_api import sync_playwright

# --- CONFIGURATION ---
BRANDS = [

    "TrueBasics Heart Omega 3"
]
COUNTRY = "IN"
OUTPUT_CSV = "data/raw/competitor_ads_dataset.csv"
IMAGES_BASE_DIR = "images/competitor_ads"

def ensure_folders(brand_name):
    # Sanitize brand name for folder creation (remove invalid characters like : / \ * ? " < > |)
    sanitized_name = "".join([c if c.isalnum() or c in " _-" else "_" for c in brand_name])
    brand_path = os.path.join(IMAGES_BASE_DIR, sanitized_name.replace(" ", "_"))
    if not os.path.exists(brand_path):
        os.makedirs(brand_path, exist_ok=True)
    return brand_path

def download_image(url, save_path, retries=3):
    if not url: return False
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Referer": "https://www.facebook.com/"
    }
    for i in range(retries):
        try:
            response = requests.get(url, headers=headers, timeout=15)
            if response.status_code == 200:
                with open(save_path, 'wb') as f:
                    f.write(response.content)
                return True
        except:
            time.sleep(1)
    return False

def scrape_brand(brand):
    print(f"\n[INFO] Starting robust scraping for: {brand}")
    brand_folder = ensure_folders(brand)
    search_url = f"https://www.facebook.com/ads/library/?active_status=all&ad_type=all&country={COUNTRY}&q={brand.replace(' ', '%20')}"
    
    ads_collected = []
    seen_ids = set()
    stats = {"ads": 0, "images": 0, "videos": 0, "carousels": 0, "creatives": 0}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--disable-blink-features=AutomationControlled"])
        context = browser.new_context(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
        page = context.new_page()

        def handle_response(response):
            if "/api/graphql/" in response.url:
                try:
                    text = response.text()
                    if text.startswith("for(;;);"): text = text[8:]
                    data = json.loads(text)
                    
                    # Search for edges in connection
                    to_search = [data]
                    while to_search:
                        curr = to_search.pop()
                        if isinstance(curr, dict):
                            # Try to find the search results connection
                            if "edges" in curr and isinstance(curr["edges"], list):
                                for edge in curr["edges"]:
                                    node = edge.get("node", {})
                                    collated = node.get("collated_results", [])
                                    for ad_item in collated:
                                        ad_id = str(ad_item.get("ad_archive_id") or ad_item.get("adArchiveID"))
                                        if ad_id and ad_id not in seen_ids:
                                            seen_ids.add(ad_id)
                                            stats["ads"] += 1
                                            
                                            snapshot = ad_item.get("snapshot", {})
                                            page_name = ad_item.get("page_name") or brand
                                            ad_text = (snapshot.get("ad_creative_bodies") or [""])[0]
                                            start_time = snapshot.get("ad_delivery_start_time") or ""
                                            
                                            creative_images = []
                                            # Image extraction
                                            for img in snapshot.get("images", []):
                                                url = img.get("resized_image_url") or img.get("url")
                                                if url: creative_images.append(url)
                                            
                                            # Carousel extraction
                                            cards = snapshot.get("cards") or snapshot.get("child_attachments") or []
                                            if cards:
                                                stats["carousels"] += 1
                                                for card in cards:
                                                    url = card.get("image_url") or card.get("resized_image_url")
                                                    if url and url not in creative_images: creative_images.append(url)
                                            
                                            is_video = bool(snapshot.get("videos"))
                                            if is_video: stats["videos"] += 1
                                            elif not cards: stats["images"] += 1
                                            
                                            if creative_images:
                                                for idx, url in enumerate(creative_images, 1):
                                                    stats["creatives"] += 1
                                                    ads_collected.append({
                                                        "brand": brand,
                                                        "ad_id": ad_id,
                                                        "creative_index": idx,
                                                        "page_name": page_name,
                                                        "ad_text": ad_text,
                                                        "ad_type": "carousel" if cards else "image",
                                                        "start_date": start_time,
                                                        "image_url": url,
                                                        "image_path": os.path.join(brand_folder, f"{ad_id}_{idx}.jpg")
                                                    })
                                            elif is_video:
                                                ads_collected.append({
                                                    "brand": brand,
                                                    "ad_id": ad_id,
                                                    "creative_index": 0,
                                                    "page_name": page_name,
                                                    "ad_text": ad_text,
                                                    "ad_type": "video",
                                                    "start_date": start_time,
                                                    "image_url": "",
                                                    "image_path": ""
                                                })
                            else:
                                for v in curr.values():
                                    if isinstance(v, (dict, list)): to_search.append(v)
                        elif isinstance(curr, list):
                            for item in curr:
                                if isinstance(item, (dict, list)): to_search.append(item)
                except: pass

        page.on("response", handle_response)
        
        # Retry mechanism for page navigation
        max_retries = 3
        success = False
        for attempt in range(max_retries):
            try:
                page.goto(search_url, wait_until="networkidle", timeout=60000)
                success = True
                break
            except Exception as e:
                print(f"[RETRY] Attempt {attempt+1}/{max_retries} failed for {brand}: {e}")
                time.sleep(5)
        
        if not success:
            print(f"[ERROR] Could not load page for {brand} after {max_retries} attempts.")
            browser.close()
            return [], stats
        
        # Scroll logic with stop condition: 10 attempts without new ads
        empty_scrolls = 0
        last_count = 0
        while empty_scrolls < 10:
            page.mouse.wheel(0, 4000)
            time.sleep(4)
            if len(seen_ids) > last_count:
                empty_scrolls = 0
                last_count = len(seen_ids)
                print(f"[PROGRESS] Collected {last_count} ads for {brand}...")
            else:
                empty_scrolls += 1
        
        browser.close()
        
    return ads_collected, stats

def main():
    all_rows = []
    brand_summaries = []
    global_total_items = 0
    
    if not os.path.exists(IMAGES_BASE_DIR):
        os.makedirs(IMAGES_BASE_DIR)
    
    # --- SKIP LOGIC ---
    already_scraped = set()
    if os.path.exists(OUTPUT_CSV):
        try:
            temp_df = pd.read_csv(OUTPUT_CSV)
            if not temp_df.empty:
                already_scraped = set(temp_df['brand'].unique())
                all_rows = temp_df.to_dict('records')
                print(f"[INFO] Found existing data for: {already_scraped}")
        except:
            pass
            
    # Explicitly skip brands the user already has elsewhere
    manual_skip = set()
    to_skip = already_scraped.union(manual_skip)
    
    brands_to_process = [b for b in BRANDS if b not in to_skip]
    
    if not brands_to_process:
        print("[INFO] All brands already scraped or skipped. Nothing to do.")
        return

    print(f"[INFO] Brands to process: {brands_to_process}")
        
    for brand in brands_to_process:
        try:
            brand_data, stats = scrape_brand(brand)
            if brand_data:
                print(f"[FETCH] Downloading {len([d for d in brand_data if d['image_path']])} creatives for {brand}...")
                for item in tqdm(brand_data, desc="Downloading"):
                    if item["image_path"] and not os.path.exists(item["image_path"]):
                        download_image(item["image_url"], item["image_path"])
                
                all_rows.extend(brand_data)
                global_total_items += len([d for d in brand_data if d['image_path']])
                brand_summaries.append(f"{brand} -> {stats['ads']} ads ({stats['images']} img, {stats['videos']} vid, {stats['carousels']} car) | {len(brand_data)} items")
            else:
                print(f"[INFO] No data collected for {brand} or failed.")
                
            pd.DataFrame(all_rows).to_csv(OUTPUT_CSV, index=False)
        except Exception as e:
            print(f"[CRITICAL ERROR] Failed to process {brand}: {e}")
            continue
        
    print("\n" + "="*50)
    print("FINAL SCRAPING SUMMARY")
    print("="*50)
    print(f"Total Image Creatives Downloaded: {global_total_items}")
    for summary in brand_summaries:
        print(summary)
    print("="*50)

if __name__ == "__main__":
    main()
