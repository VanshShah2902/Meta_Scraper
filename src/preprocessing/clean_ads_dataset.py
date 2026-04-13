import os
import pandas as pd
import cv2
from PIL import Image
import imagehash
from tqdm import tqdm

def main():
    print("Step 1 - Load Dataset")
    input_csv = "data/raw/competitor_ads_dataset.csv"
    if not os.path.exists(input_csv):
        print(f"Error: {input_csv} not found. Please ensure it is in the current directory.")
        return
        
    df = pd.read_csv(input_csv)
    
    initial_rows = len(df)
    unique_ads = df['ad_id'].nunique() if 'ad_id' in df.columns else 0
    unique_image_paths = df['image_path'].nunique() if 'image_path' in df.columns else 0
    
    print(f"Total rows: {initial_rows}")
    print(f"Unique ads: {unique_ads}")
    print(f"Unique image paths: {unique_image_paths}")
    
    print("\nStep 2 - Remove Duplicate Rows")
    # Remove duplicate rows based on brand, ad_id, creative_index
    df.drop_duplicates(subset=['brand', 'ad_id', 'creative_index'], inplace=True)
    df.to_csv("clean_step1.csv", index=False)
    after_duplicate_rows = len(df)
    print(f"Rows after duplicate removal: {after_duplicate_rows}")
    
    print("\nStep 3 - Remove Rows with Missing Images")
    # Filter rows where image_path does not exist on disk
    df = df[df['image_path'].apply(lambda x: pd.notnull(x) and os.path.exists(str(x)))]
    df.to_csv("clean_step2_images_exist.csv", index=False)
    after_missing_images = len(df)
    print(f"Rows after missing images removed: {after_missing_images}")
    
    print("\nStep 4 - Compute Image Hashes")
    tqdm.pandas(desc="Computing Hashes")
    
    def get_hash(path):
        try:
            with Image.open(str(path)) as img:
                return str(imagehash.phash(img))
        except Exception:
            return None
            
    df['image_hash'] = df['image_path'].progress_apply(get_hash)
    # Remove rows where hash could not be computed
    df = df[df['image_hash'].notnull()]
    
    print("\nStep 5 - Remove Exact Duplicate Images")
    df.drop_duplicates(subset=['image_hash'], inplace=True)
    df.to_csv("clean_step3_hash_deduped.csv", index=False)
    after_exact_dedupe = len(df)
    print(f"Rows after exact hash dedupe: {after_exact_dedupe}")
    
    print("\nStep 6 - Remove Near-Duplicate Creatives")
    accepted_hashes = []
    keep_indices = []
    
    # Pre-parse hashes for speed
    parsed_hashes = {}
    for idx, row in df.iterrows():
        try:
            parsed_hashes[idx] = imagehash.hex_to_hash(row['image_hash'])
        except Exception:
            parsed_hashes[idx] = None
            
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Near Deduplicating"):
        current_hash = parsed_hashes.get(idx)
        if current_hash is None:
            continue
            
        is_duplicate = False
        for accepted in accepted_hashes:
            if current_hash - accepted < 5:
                is_duplicate = True
                break
                
        if not is_duplicate:
            accepted_hashes.append(current_hash)
            keep_indices.append(idx)
            
    df = df.loc[keep_indices]
    df.to_csv("clean_step4_near_deduped.csv", index=False)
    after_near_dedupe = len(df)
    print(f"Rows after near hash dedupe: {after_near_dedupe}")
    
    print("\nStep 7 - Remove Small or Broken Images")
    valid_indices = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Filtering Images"):
        path = str(row['image_path'])
        img = cv2.imread(path)
        if img is not None:
            height, width = img.shape[:2]
            if height >= 200 and width >= 200:
                valid_indices.append(idx)
                
    df = df.loc[valid_indices]
    df.to_csv("clean_step5_filtered_images.csv", index=False)
    after_filtering = len(df)
    print(f"Rows after filtering small/broken images: {after_filtering}")
    
    print("\nStep 8 - Normalize Image Size")
    output_dir = "data/processed/cleaned_dataset"
    os.makedirs(output_dir, exist_ok=True)
    
    new_image_paths = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Resizing Images"):
        old_path = str(row['image_path'])
        brand = str(row['brand'])
        
        brand_dir = os.path.join(output_dir, "images", brand)
        os.makedirs(brand_dir, exist_ok=True)
        
        filename = os.path.basename(old_path)
        new_path = os.path.join(brand_dir, filename)
        
        try:
            img = cv2.imread(old_path)
            if img is not None:
                resized = cv2.resize(img, (512, 512))
                cv2.imwrite(new_path, resized)
                new_image_paths.append(new_path.replace("\\", "/"))
            else:
                new_image_paths.append(None)
        except Exception:
            new_image_paths.append(None)
            
    df['image_path'] = new_image_paths
    df = df[df['image_path'].notnull()]
    
    print("\nStep 9 - Rebuild Final Dataset")
    final_columns = ['brand', 'ad_id', 'creative_index', 'ad_text', 'start_date', 'image_path', 'image_hash']
    available_columns = [col for col in final_columns if col in df.columns]
    df_final = df[available_columns]
    
    final_csv_path = os.path.join(output_dir, "final_clean_dataset.csv")
    df_final.to_csv(final_csv_path, index=False)
    final_size = len(df_final)
    
    print("\nStep 10 - Print Summary")
    print("\n--- Summary ---")
    print(f"Initial creatives: {initial_rows}")
    print(f"After duplicate rows removed: {after_duplicate_rows}")
    print(f"After missing images removed: {after_missing_images}")
    # Example just says "After hash dedupe: " wait, we log both steps, but let's summarize as expected
    print(f"After exact hash dedupe: {after_exact_dedupe}")
    print(f"After near hash dedupe (final hash dedupe count): {after_near_dedupe}")
    print(f"After filtering: {after_filtering}")
    print(f"\nFinal dataset: {final_size} creatives")
    print("\nDone! Pipeline complete.")

if __name__ == "__main__":
    main()
