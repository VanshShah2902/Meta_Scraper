import os
import time
import json
import requests
from playwright.sync_api import sync_playwright

def scrape_inspect(brand):
    search_url = f"https://www.facebook.com/ads/library/?active_status=all&ad_type=all&country=IN&q={brand.replace(' ', '%20')}"
    
    found_ad = False

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--disable-blink-features=AutomationControlled"])
        context = browser.new_context(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
        page = context.new_page()
        
        def handle_response(response):
            nonlocal found_ad
            if "graphql" in response.url and not found_ad:
                try:
                    text = response.text()
                    for line in text.splitlines():
                        try:
                            data = json.loads(line)
                            # Deep search for an adArchiveID to find a sample ad
                            to_check = [data]
                            while to_check:
                                curr = to_check.pop()
                                if isinstance(curr, dict):
                                    if "adArchiveID" in curr:
                                        print("\n--- FOUND AD DATA STRUCTURE ---")
                                        # Print a subset of the dictionary to see structure
                                        # Focus on snapshot or where creative data is
                                        keys = list(curr.keys())
                                        print(f"Keys available: {keys}")
                                        if "snapshot" in curr:
                                            print("Snapshot keys:", list(curr["snapshot"].keys()))
                                            # Print a bit of snapshot to see where images/text are
                                            sample_snapshot = {k: curr["snapshot"][k] for k in ["ad_creative_bodies", "images", "ad_delivery_start_time"] if k in curr["snapshot"]}
                                            print("Sample Snapshot Data:", json.dumps(sample_snapshot, indent=2))
                                        else:
                                            # If no snapshot, print the whole object briefly
                                            print("Full Object (first 500 chars):", json.dumps(curr)[:500])
                                        
                                        found_ad = True
                                        return
                                    else:
                                        for v in curr.values():
                                            if isinstance(v, (dict, list)):
                                                to_check.append(v)
                                elif isinstance(curr, list):
                                    for item in curr:
                                        if isinstance(item, (dict, list)):
                                            to_check.append(item)
                        except: pass
                except: pass

        page.on("response", handle_response)
        page.goto(search_url, wait_until="networkidle")
        
        for _ in range(3):
            page.mouse.wheel(0, 2000)
            time.sleep(3)
            if found_ad: break
            
        browser.close()

if __name__ == "__main__":
    scrape_inspect("Kapiva")
