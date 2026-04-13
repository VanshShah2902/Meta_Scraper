import time
from playwright.sync_api import sync_playwright

def diagnostics(brand):
    search_url = f"https://www.facebook.com/ads/library/?active_status=all&ad_type=all&country=IN&q={brand.replace(' ', '%20')}"
    
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--disable-blink-features=AutomationControlled"])
        context = browser.new_context(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
        page = context.new_page()
        
        print(f"Navigating to {search_url}...")
        page.goto(search_url, wait_until="networkidle")
        time.sleep(5)
        
        page.screenshot(path="diagnostics.png")
        with open("diagnostics.html", "w", encoding="utf-8") as f:
            f.write(page.content())
            
        print("Diagnostics saved: diagnostics.png and diagnostics.html")
        browser.close()

if __name__ == "__main__":
    diagnostics("Kapiva")
