import os
import time
import json
from playwright.sync_api import sync_playwright

def scrape_inspect_wide(brand):
    search_url = f"https://www.facebook.com/ads/library/?active_status=all&ad_type=all&country=IN&q={brand.replace(' ', '%20')}"
    
    found_data = False

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--disable-blink-features=AutomationControlled"])
        context = browser.new_context(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
        page = context.new_page()
        
        def handle_response(response):
            nonlocal found_data
            if found_data: return
            
            try:
                # Check if it's a likely data response (not images, scripts, etc.)
                if "application/json" in response.headers.get("content-type", "") or "text/plain" in response.headers.get("content-type", ""):
                    text = response.text()
                    if "adArchiveID" in text:
                        print(f"\n--- MATCHED RESPONSE FROM: {response.url[:100]}... ---")
                        # Try to find exactly where the adArchiveID is and show some context
                        idx = text.find("adArchiveID")
                        # Print around the match to see structure
                        start = max(0, idx - 500)
                        end = min(len(text), idx + 2000)
                        print("Context around adArchiveID:")
                        print(text[start:end])
                        found_data = True
            except:
                pass

        page.on("response", handle_response)
        page.goto(search_url, wait_until="networkidle")
        
        for _ in range(10):
            page.mouse.wheel(0, 3000)
            time.sleep(3)
            if found_data: break
            
        browser.close()

if __name__ == "__main__":
    scrape_inspect_wide("Kapiva")
