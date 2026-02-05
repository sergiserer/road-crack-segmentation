import os
import cv2
import numpy as np
from torch.utils.data import Dataset as BaseDataset

class RoadDataset(BaseDataset):
    """
    Dataset class to load images and masks for road segmentation.
    Robust against non-image files and missing masks.
    """
    
    def __init__(self, images_dir, masks_dir, augmentation=None, preprocessing=None):
        # Filter: Only load files ending in .jpg (ignores system files)
        self.ids = [f for f in os.listdir(images_dir) if f.lower().endswith('.jpg')]
        self.ids.sort()
        
        self.images_fps = [os.path.join(images_dir, image_id) for image_id in self.ids]
        
        # Assumption: Images are .jpg and masks are .png
        self.masks_fps = [os.path.join(masks_dir, image_id.replace('.jpg', '.png')) for image_id in self.ids]
        
        self.augmentation = augmentation
        self.preprocessing = preprocessing
    
    def __getitem__(self, i):
        # 1. Read Image
        image_path = self.images_fps[i]
        image = cv2.imread(image_path)
        
        # Check for corrupt images
        if image is None:
            raise ValueError(f"Error reading image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 2. Read Mask
        mask_path = self.masks_fps[i]
        mask = cv2.imread(mask_path, 0)
        
        # Check for missing masks
        if mask is None:
             raise ValueError(f"Error reading mask: {mask_path}")

        if mask.max() > 1:
            mask = mask / 255.0
            
        mask = np.expand_dims(mask, axis=-1)

        # 3. Apply Augmentation
        if self.augmentation:
            sample = self.augmentation(image=image, mask=mask)
            image, mask = sample['image'], sample['mask']
            
        # 4. Apply Preprocessing
        if self.preprocessing:
            sample = self.preprocessing(image=image, mask=mask)
            image, mask = sample['image'], sample['mask']
            
        return image, mask
        
    def __len__(self):
        return len(self.ids)