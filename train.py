import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
from tqdm import tqdm

# Local imports
from src.dataset import RoadDataset
from src.augmentations import get_training_augmentation, get_validation_augmentation, get_preprocessing

# --- CONFIGURATION V2.0 ---
#  UnetPlusPlus  y ResNet34 
ENCODER = 'resnet34' 
ENCODER_WEIGHTS = 'imagenet'
CLASSES = ['crack']
ACTIVATION = 'sigmoid'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# PATHS
DATA_DIR = './data'
IMAGES_DIR = os.path.join(DATA_DIR, 'image')
MASKS_DIR = os.path.join(DATA_DIR, 'masks_converted')

# HYPERPARAMETERS
BATCH_SIZE = 8  
LEARNING_RATE = 0.0001
EPOCHS = 100    
PATIENCE = 15

def main():
    print(f"--- STARTING TRAINING V2 (Advanced) ON: {DEVICE} ---")

    #  Arquitectura UnetPlusPlus
    model = smp.UnetPlusPlus(
        encoder_name=ENCODER, 
        encoder_weights=ENCODER_WEIGHTS, 
        classes=len(CLASSES), 
        activation=ACTIVATION
    )
    
    preprocessing_fn = smp.encoders.get_preprocessing_fn(ENCODER, ENCODER_WEIGHTS)
    model.to(DEVICE)

    # Load Data
    full_dataset = RoadDataset(
        IMAGES_DIR, 
        MASKS_DIR, 
        augmentation=get_training_augmentation(), 
        preprocessing=get_preprocessing(preprocessing_fn)
    )

    train_size = int(0.9 * len(full_dataset))
    valid_size = len(full_dataset) - train_size
    train_dataset, valid_dataset = random_split(full_dataset, [train_size, valid_size])
    
    valid_dataset.dataset.augmentation = get_validation_augmentation()

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"Images: {len(train_dataset)} Train, {len(valid_dataset)} Validation")

    # Loss Híbrida (Dice + BCE)
    dice_loss = smp.losses.DiceLoss(mode='binary')
    bce_loss = nn.BCELoss() # Binary Cross Entropy

    def criterion(outputs, masks):
        return dice_loss(outputs, masks) + bce_loss(outputs, masks)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Scheduler (Reduce LR si se estanca)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, 
    )

    # 4. Training Loop
    best_iou_score = 0.0 # Ahora nos guiamos por IoU, no por Loss
    train_losses = []
    valid_iou_scores = []
    trigger_times = 0

    for epoch in range(EPOCHS):
        print(f"\nEpoch: {epoch + 1}/{EPOCHS} | LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # --- TRAIN ---
        model.train()
        epoch_train_loss = 0
        
        loop = tqdm(train_loader, desc="Training")
        
        for images, masks in loop:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks) # Loss Híbrida
            
            loss.backward()
            optimizer.step()

            epoch_train_loss += loss.item()
            loop.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = epoch_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # --- VALIDATION ---
        model.eval()
        epoch_iou_score = 0
        
        with torch.no_grad():
            for images, masks in valid_loader:
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)
                
                outputs = model(images)
                # Metrics
                tp, fp, fn, tn = smp.metrics.get_stats(outputs, masks.long(), mode='binary', threshold=0.5)
                iou = smp.metrics.iou_score(tp, fp, fn, tn, reduction="micro-imagewise")
                epoch_iou_score += iou.item()

        avg_iou_score = epoch_iou_score / len(valid_loader)
        valid_iou_scores.append(avg_iou_score)
        
        # Update Scheduler
        scheduler.step(avg_iou_score)

        print(f"  Loss: {avg_train_loss:.4f} | Val IoU: {avg_iou_score * 100:.2f}%")

        # --- SAVE BEST MODEL ---
        if avg_iou_score > best_iou_score:
            best_iou_score = avg_iou_score
            torch.save(model, './best_model.pth')
            print(f"  NEW RECORD! Model Saved ({avg_iou_score*100:.2f}%)")
            trigger_times = 0
        else:
            trigger_times += 1
            print(f"  No improvement for {trigger_times} epochs.")
            
            if trigger_times >= PATIENCE:
                print(f"\nEarly Stopping Triggered.")
                break

    print("\n--- TRAINING FINISHED ---")
    print(f"Best IoU achieved: {best_iou_score*100:.2f}%")

if __name__ == '__main__':
    main()