import os
import pandas as pd
import cv2
import numpy as np
import easyocr
from tqdm import tqdm
from ultralytics import YOLO
from sklearn.cluster import KMeans
import warnings

warnings.filterwarnings('ignore')

def extract_features():
    input_csv = "data/processed/creative_dataset_ready.csv"
    output_csv = "data/processed/creative_features_dataset.csv"

    print("Step 1 — Load Dataset")
    if not os.path.exists(input_csv):
        print(f"Error: {input_csv} not found.")
        return

    df = pd.read_csv(input_csv)
    
    initial_rows = len(df)
    print(f"Total initial rows: {initial_rows}")
    
    df = df[df['image_path'].apply(lambda x: pd.notnull(x) and os.path.exists(str(x)))]
    valid_rows = len(df)
    if initial_rows != valid_rows:
        print(f"Warning: {initial_rows - valid_rows} rows had missing images despite prior validation.")

    print("\nStep 2 — Initialize Models")
    print("Loading YOLOv8...")
    yolo_model = YOLO("models/yolov8n.pt")  # Will download if not present
    print("Loading EasyOCR...")
    reader = easyocr.Reader(['en'], gpu=True) # Will fallback to CPU if no GPU
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    features_list = []
    skipped_count = 0

    print("\nStep 3 to 9 — Iterate Through Images & Extract Features")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting Features"):
        img_path = str(row['image_path'])
        
        # Load image
        img = cv2.imread(img_path)
        if img is None:
            skipped_count += 1
            continue

        # Convert colors for different tools
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        h, w = img.shape[:2]
        img_area = h * w
        
        # Step 4: Extract Basic Image Features
        aspect_ratio = w / h if h > 0 else 0
        brightness = np.mean(img_gray) / 255.0
        contrast = np.std(img_gray)

        # Step 5: Extract Color Features
        # Sample pixels for KMeans to speed it up
        sampled_pixels = img_rgb.reshape((-1, 3))
        if len(sampled_pixels) > 10000:
            indices = np.random.choice(len(sampled_pixels), 10000, replace=False)
            sampled_pixels = sampled_pixels[indices]
            
        kmeans = KMeans(n_clusters=3, n_init=3, random_state=42)
        kmeans.fit(sampled_pixels)
        dominant_colors = kmeans.cluster_centers_
        labels = kmeans.labels_
        counts = np.bincount(labels)
        dominant_color_hex = '#%02x%02x%02x' % tuple(dominant_colors[np.argmax(counts)].astype(int))
        
        # Unique color count approx
        # Quantize to 32 bins per channel to get an estimate of unique colors
        quantized = (img_rgb // 32) * 32
        _, color_counts = np.unique(quantized.reshape(-1, 3), axis=0, return_counts=True)
        color_count = len(color_counts)
        
        saturation_mean = np.mean(img_hsv[:, :, 1])

        # Step 6 & 9: Object Detection (YOLOv8) & Layout
        results = yolo_model(img, verbose=False)[0]
        boxes = results.boxes
        
        object_count = len(boxes)
        person_count = 0
        product_detected = False
        product_centered = False
        
        # YOLOv8 COCO Classes: 0: person, 39: bottle, 41: cup, 45: bowl (food-ish), etc.
        product_classes = [39, 41, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55] 
        
        for box in boxes:
            cls_id = int(box.cls[0])
            xyxy = box.xyxy[0].cpu().numpy()
            
            if cls_id == 0:
                person_count += 1
                
            if cls_id in product_classes:
                product_detected = True
                
                # Check if centered
                box_center_x = (xyxy[0] + xyxy[2]) / 2
                box_center_y = (xyxy[1] + xyxy[3]) / 2
                
                if (0.3 * w) < box_center_x < (0.7 * w) and (0.3 * h) < box_center_y < (0.7 * h):
                    product_centered = True

        # Step 7: Face Detection
        faces = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        faces_count = len(faces)
        face_area_total = sum([fw*fh for (fx, fy, fw, fh) in faces])
        face_area_ratio = face_area_total / img_area if img_area > 0 else 0

        # Step 8: OCR Text Features
        ocr_results = reader.readtext(img_rgb)
        
        text_word_count = len(ocr_results)
        text_char_count = sum(len(res[1]) for res in ocr_results)
        
        text_area_total = 0
        text_top = False
        text_bottom = False
        
        for bbox, text, prob in ocr_results:
            # bbox is [top-left, top-right, bottom-right, bottom-left]
            xs = [pt[0] for pt in bbox]
            ys = [pt[1] for pt in bbox]
            
            box_w = max(xs) - min(xs)
            box_h = max(ys) - min(ys)
            text_area_total += box_w * box_h
            
            box_center_y = (max(ys) + min(ys)) / 2
            
            if box_center_y < (0.3 * h):
                text_top = True
            if box_center_y > (0.7 * h):
                text_bottom = True
                
        text_area_ratio = text_area_total / img_area if img_area > 0 else 0
        text_area_ratio = min(1.0, text_area_ratio) # Clamp to max 1.0 just in case bounding boxes overlap

        # Step 10: Build Feature Vector
        feature_row = {
            'creative_id': row.get('creative_id', ''),
            'brand': row.get('brand', ''),
            'faces_count': faces_count,
            'person_count': person_count,
            'object_count': object_count,
            'product_detected': int(product_detected),
            'text_word_count': text_word_count,
            'text_area_ratio': round(text_area_ratio, 4),
            'dominant_color': dominant_color_hex,
            'brightness': round(brightness, 4),
            'contrast': round(contrast, 4),
            'aspect_ratio': round(aspect_ratio, 4),
            'image_width': w,
            'image_height': h,
            'image_path': img_path,
            # Extra metrics as requested implicitly or explicitly useful:
            'color_count': color_count,
            'saturation_mean': round(saturation_mean, 2),
            'face_area_ratio': round(face_area_ratio, 4),
            'text_char_count': text_char_count,
            'text_top': int(text_top),
            'text_bottom': int(text_bottom),
            'product_centered': int(product_centered)
        }
        
        features_list.append(feature_row)

    print("\nStep 11 — Save Feature Dataset")
    final_df = pd.DataFrame(features_list)
    
    # Enforce exact column list requested in prompt step 10, while keeping extra features 
    required_cols = [
        'creative_id', 'brand', 'faces_count', 'person_count', 'object_count', 
        'product_detected', 'text_word_count', 'text_area_ratio', 'dominant_color', 
        'brightness', 'contrast', 'aspect_ratio', 'image_width', 'image_height', 'image_path'
    ]
    extra_cols = [c for c in final_df.columns if c not in required_cols]
    final_cols = required_cols + extra_cols
    final_df = final_df[final_cols]
    
    final_df.to_csv(output_csv, index=False)
    
    print("\nStep 12 — Print Summary")
    print(f"Creatives processed: {len(features_list)}")
    print(f"Skipped images: {skipped_count}")
    print(f"Final feature dataset rows: {len(final_df)}")

    print("\nDone! Visual and textual features extracted successfully.")

if __name__ == "__main__":
    extract_features()
