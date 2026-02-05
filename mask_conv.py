import os
import cv2
import numpy as np
from tqdm import tqdm

# --- CONFIGURATION ---
CARPETA_ORIGEN = './data/seg'  # Location of .seg files
CARPETA_DESTINO = './data/masks_converted' # Output location for .png files

# Ensure output directory exists
os.makedirs(CARPETA_DESTINO, exist_ok=True)

def parse_seg_file(filepath):
    """Reads .seg file and returns a binary mask image."""
    with open(filepath, 'r') as f:
        lines = f.readlines()

    # 1. Read header to determine size
    width = 0
    height = 0
    start_data_idx = 0
    
    for i, line in enumerate(lines):
        line = line.strip()
        if line.startswith('width'):
            width = int(line.split()[1])
        elif line.startswith('height'):
            height = int(line.split()[1])
        elif line == 'data':
            start_data_idx = i + 1
            break
    
    if width == 0 or height == 0:
        print(f"Error: Width/height not found in {filepath}")
        return None

    # 2. Create black canvas (all zeros, uint8)
    mask = np.zeros((height, width), dtype=np.uint8)

    # 3. Paint segments
    # Line format: class row start_col end_col
    for i in range(start_data_idx, len(lines)):
        parts = lines[i].strip().split()
        if len(parts) != 4:
            continue
            
        class_id = int(parts[0])
        row = int(parts[1])
        start_col = int(parts[2])
        end_col = int(parts[3])

        # If class is 1 (Crack), paint white (255)
        if class_id == 1:
            mask[row, start_col : end_col + 1] = 255 

    return mask

archivos = [f for f in os.listdir(CARPETA_ORIGEN) if f.endswith('.seg')]
print(f"Found {len(archivos)} .seg files to convert...")

for nombre_archivo in tqdm(archivos):
    ruta_seg = os.path.join(CARPETA_ORIGEN, nombre_archivo)
    
    # Generate mask
    mask_img = parse_seg_file(ruta_seg)
    
    if mask_img is not None:
        # Save as PNG with the same name
        nombre_png = nombre_archivo.replace('.seg', '.png')
        ruta_png = os.path.join(CARPETA_DESTINO, nombre_png)
        cv2.imwrite(ruta_png, mask_img)

print("\nConversion finished.")
print(f"New masks are in: {CARPETA_DESTINO}")