import os
import cv2
import numpy as np
from tqdm import tqdm

# --- CONFIGURATION ---
SOURCE_DIR = './data/crack500_masks'

DEST_DIR = './data/masks_converted'


# Ensure output directory exists
os.makedirs(DEST_DIR, exist_ok=True)

def convert_jpg_to_png():
    # Get all jpg files
    files = [f for f in os.listdir(SOURCE_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.bmp'))]
    print(f"Found {len(files)} masks to convert in {SOURCE_DIR}...")

    for filename in tqdm(files):
        # 1. Read the JPG mask
        img_path = os.path.join(SOURCE_DIR, filename)
        
        # Read as grayscale (0)
        mask = cv2.imread(img_path, 0)
        
        if mask is None:
            print(f"Error reading: {filename}")
            continue

        # 2. CLEANING STEP (Thresholding)
        # JPG compression creates gray artifacts (values like 10, 200, etc.)
        # This forces every pixel to be strictly Black (0) or White (255)
        _, mask_binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        # 3. Create new name
        name_no_ext = os.path.splitext(filename)[0]
        new_filename = f"{name_no_ext}.png"
        save_path = os.path.join(DEST_DIR, new_filename)

        # 4. Save as PNG (lossless)
        cv2.imwrite(save_path, mask_binary)

    print("\nConversion finished.")
    print(f"Clean PNG masks saved to: {DEST_DIR}")

if __name__ == '__main__':
    convert_jpg_to_png()