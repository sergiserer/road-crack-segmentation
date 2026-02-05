import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp
import math
from tqdm import tqdm

# --- CONFIGURATION ---
MODEL_PATH = './models/best_model.pth'
IMAGE_PATH = './data/image/118.jpg'  # <--- Set your image path here
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Encoder config (Must match training settings)
ENCODER = 'resnet34' 
ENCODER_WEIGHTS = 'imagenet'
CROP_SIZE = 320 

def preprocess_image(img, preprocessing_fn):
    img = img.astype('float32')
    img = preprocessing_fn(img)
    img = np.transpose(img, (2, 0, 1)) # HWC -> CHW
    img = torch.from_numpy(img).float().unsqueeze(0) # Add batch dim
    return img

def predict_sliding_window(model, image_path, crop_size=320):
    # 1. Load original image
    full_image = cv2.imread(image_path)
    if full_image is None: raise FileNotFoundError(f"File not found: {image_path}")
    full_image = cv2.cvtColor(full_image, cv2.COLOR_BGR2RGB)
    
    h, w, c = full_image.shape
    
    preprocessing_fn = smp.encoders.get_preprocessing_fn(ENCODER, ENCODER_WEIGHTS)
    
    # Empty maps for accumulation
    prediction_map = np.zeros((h, w), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.float32) 
    
    # 2. Calculate steps with overlap
    stride = int(crop_size * 0.8) # 20% overlap
    
    rows = math.ceil((h - crop_size) / stride) + 1
    cols = math.ceil((w - crop_size) / stride) + 1
    
    print(f"--- Processing image {w}x{h} in {rows*cols} tiles... ---")
    
    model.eval()
    
    with torch.no_grad():
        for y in tqdm(range(0, h, stride), desc="Scanning rows"):
            for x in range(0, w, stride):
                # Adjust coordinates
                y_start = min(y, h - crop_size)
                x_start = min(x, w - crop_size)
                y_end = y_start + crop_size
                x_end = x_start + crop_size
                
                patch = full_image[y_start:y_end, x_start:x_end]
                
                # Predict patch
                tensor = preprocess_image(patch, preprocessing_fn).to(DEVICE)
                output = model(tensor)
                prob_patch = output.sigmoid().cpu().numpy()[0, 0, :, :]
                
                # Accumulate
                prediction_map[y_start:y_end, x_start:x_end] += prob_patch
                count_map[y_start:y_end, x_start:x_end] += 1

    # 3. Average the overlaps
    final_prob = prediction_map / count_map
    
    return full_image, final_prob

def visualize_result(image, prob_map):
    # Threshold increased to 0.65 to ignore background noise/texture
    THRESHOLD = 0.65 
    
    print(f"\n--- PROBABILITY DIAGNOSTICS ---")
    print(f"Min certainty: {prob_map.min():.4f}")
    print(f"Max certainty (Crack):  {prob_map.max():.4f}")
    print(f"Mean (Background noise):   {prob_map.mean():.4f}")
    
    # Create clean binary mask
    mask = (prob_map > THRESHOLD).astype(np.uint8)
    
    plt.figure(figsize=(18, 6))
    
    # 1. Original Image
    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Original Image")
    plt.axis('off')
    
    # 2. Heatmap
    plt.subplot(1, 3, 2)
    plt.imshow(prob_map, cmap='plasma', vmin=0, vmax=1) 
    plt.title("Heatmap")
    plt.axis('off')
    
    # 3. Final Result
    plt.subplot(1, 3, 3)
    overlay = image.copy()
    
    # Paint cracks in Neon Green
    overlay[mask == 1] = [0, 255, 0] 
    
    # Blend with transparency
    cv2.addWeighted(overlay, 0.6, image, 0.4, 0, overlay)
    
    plt.imshow(overlay)
    plt.title("Final Detection") 
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    print(f"Loading model from {MODEL_PATH}...")
    
    if torch.cuda.is_available():
        model = torch.load(MODEL_PATH, weights_only=False)
    else:
        model = torch.load(MODEL_PATH, map_location=torch.device('cpu'), weights_only=False)
    
    try:
        img, probs = predict_sliding_window(model, IMAGE_PATH, CROP_SIZE)
        visualize_result(img, probs)
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")