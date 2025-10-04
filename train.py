import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from tqdm import tqdm
import os
import numpy as np

# Import the model and MONAI data processing
from model import UNet3D
from data_processing import BRATSDataModule, postprocess_label

# Loss function combining Dice and CrossEntropy (with background exclusion)
class DiceCELoss(nn.Module):
    def __init__(self, num_classes=4, smooth=1e-5, ce_weight=None):
        super().__init__()
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss(weight=ce_weight)
        self.num_classes = num_classes
        
    def forward(self, pred, target):
        ce_loss = self.ce(pred, target)
        
        # Dice loss (exclude background class 0)
        pred_softmax = torch.softmax(pred, dim=1)
        target_onehot = torch.nn.functional.one_hot(target, num_classes=self.num_classes).permute(0, 4, 1, 2, 3)
        
        # Exclude background (class 0)
        pred_softmax = pred_softmax[:, 1:]
        target_onehot = target_onehot[:, 1:]
        
        intersection = torch.sum(pred_softmax * target_onehot, dim=(2, 3, 4))
        union = torch.sum(pred_softmax, dim=(2, 3, 4)) + torch.sum(target_onehot, dim=(2, 3, 4))
        
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1. - dice.mean()
        
        return ce_loss + dice_loss

def calculate_brats_dice_per_sample(pred, target, smooth=1e-5):
    """
    Calculate BRATS region Dice scores for a single sample
    Returns: dice_WT, dice_TC, dice_ET
    """
    # WT: Whole Tumor (labels 1,2,3)
    pred_WT = (pred >= 1)
    target_WT = (target >= 1)
    intersection_WT = (pred_WT & target_WT).sum().float()
    union_WT = pred_WT.sum().float() + target_WT.sum().float()
    dice_WT = (2. * intersection_WT + smooth) / (union_WT + smooth)

    # TC: Tumor Core (labels 1,3)
    pred_TC = ((pred == 1) | (pred == 3))
    target_TC = ((target == 1) | (target == 3))
    intersection_TC = (pred_TC & target_TC).sum().float()
    union_TC = pred_TC.sum().float() + target_TC.sum().float()
    dice_TC = (2. * intersection_TC + smooth) / (union_TC + smooth)

    # ET: Enhancing Tumor (label 3)
    pred_ET = (pred == 3)
    target_ET = (target == 3)
    intersection_ET = (pred_ET & target_ET).sum().float()
    union_ET = pred_ET.sum().float() + target_ET.sum().float()
    dice_ET = (2. * intersection_ET + smooth) / (union_ET + smooth)

    return dice_WT, dice_TC, dice_ET

def train_model(data_dir, epochs=100, batch_size=2, lr=1e-4, patch_size=(128, 128, 128)):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Total device count: {torch.cuda.device_count()}")
    torch.cuda.empty_cache()

    # Initialize model
    model = UNet3D(in_channels=4, out_channels=4)
    model = nn.DataParallel(model)
    model.to(device)
    
    # Initialize MONAI data module
    data_module = BRATSDataModule(
        data_dir=data_dir,
        batch_size=batch_size,
        patch_size=patch_size,
        cache_rate=0.1,  # Cache 10% of data for faster loading
        num_workers=4,
        use_adaptive_patch=False  # Use adaptive patching to handle varying image sizes
    )
    
    # Get data loaders
    train_loader, val_loader = data_module.get_dataloaders()

    # Compute class weights for CE loss
    num_classes = 4
    total_counts = torch.zeros(num_classes, dtype=torch.float)
    
    print("Calculating class weights...")
    num_batches = len(train_loader)
    pbar = tqdm(total=num_batches, desc="Scanning training data (batches)")
    
    with torch.no_grad():
        for batch_data in train_loader:
            pbar.update(1)
            
            # Extract labels from MONAI batch format
            y = batch_data['seg'].to(device)
            y = y.long() 
            y = postprocess_label(y)  # Convert BRATS labels (0,1,2,4) to (0,1,2,3)
            
            # Handle multiple patches per sample (only if using RandCropByPosNegLabeld)
            if y.dim() == 5:  # (B, N, H, W, D) format from RandCropByPosNegLabeld
                B, N, H, W, D = y.shape
                y = y.view(B * N, H, W, D)
            elif y.dim() == 4:  # (B, H, W, D) format from RandSpatialCropd
                pass  # Already in correct format
            
            counts = torch.bincount(y.view(-1), minlength=num_classes)
            total_counts += counts.cpu()
        
        pbar.close()
    
    # Handle missing classes
    total_counts = torch.clamp(total_counts, min=1)
    class_weights = 1.0 / total_counts
    class_weights = class_weights / class_weights.sum() * num_classes
    class_weights = class_weights.to(device)
    print(f"Class weights: {class_weights.cpu().numpy()}")
    
    # Initialize loss, optimizer
    criterion = DiceCELoss(num_classes=4, ce_weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5, factor=0.5)
    scaler = GradScaler()
    
    best_dice = 0.0
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        
        for batch_data in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            # Extract data from MONAI batch format
            # Concatenate modalities along channel dimension
            x = torch.cat([
                batch_data['flair'], 
                batch_data['t1'], 
                batch_data['t1ce'], 
                batch_data['t2']
            ], dim=1)  # Shape: (B, 4, H, W, D) or (B, N, 4, H, W, D)
            
            y = batch_data['seg']
            y = postprocess_label(y)
            
            # Handle multiple patches per sample (only if using RandCropByPosNegLabeld)
            if x.dim() == 6:  # (B, N, C, H, W, D) format from RandCropByPosNegLabeld
                B, N, C, H, W, D = x.shape
                x = x.view(B * N, C, H, W, D)
                y = y.view(B * N, H, W, D)
            elif x.dim() == 5:  # (B, C, H, W, D) format from RandSpatialCropd
                pass  # Already in correct format
            
            x = x.to(device)
            y = y.to(device)
            if y.dim() == 5 and y.shape[1] == 1:
                y = y.squeeze(1)
            y = y.long() 
            optimizer.zero_grad()

            with autocast(device_type='cuda'):
                outputs = model(x)
                loss = criterion(outputs, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        all_dice_WT = []
        all_dice_TC = []
        all_dice_ET = []
        
        with torch.no_grad():
            for batch_data in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                # Extract data from MONAI batch format
                x = torch.cat([
                    batch_data['flair'], 
                    batch_data['t1'], 
                    batch_data['t1ce'], 
                    batch_data['t2']
                ], dim=1)
                
                y = batch_data['seg']
                y = postprocess_label(y)
                
                # Handle multiple patches per sample (only if using RandCropByPosNegLabeld)
                if x.dim() == 6:  # (B, N, C, H, W, D) format
                    B, N, C, H, W, D = x.shape
                    x = x.view(B * N, C, H, W, D)
                    y = y.view(B * N, H, W, D)
                elif x.dim() == 5:  # (B, C, H, W, D) format
                    pass  # Already in correct format
                
                x = x.to(device)
                y = y.to(device)
                if y.dim() == 5 and y.shape[1] == 1:
                    y = y.squeeze(1)
                y = y.long()
                outputs = model(x)
                loss = criterion(outputs, y)
                val_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)

                for i in range(preds.shape[0]):
                    dice_WT, dice_TC, dice_ET = calculate_brats_dice_per_sample(preds[i], y[i])
                    all_dice_WT.append(dice_WT.item())
                    all_dice_TC.append(dice_TC.item())
                    all_dice_ET.append(dice_ET.item())
        
        # Calculate metrics
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        # Handle empty validation results
        if not all_dice_WT:
            print("⚠️ Warning: No validation dice scores computed!")
            mean_dice_WT = mean_dice_TC = mean_dice_ET = mean_dice = 0.0
        else:
            mean_dice_WT = np.mean(all_dice_WT)
            mean_dice_TC = np.mean(all_dice_TC)
            mean_dice_ET = np.mean(all_dice_ET)
            mean_dice = (mean_dice_WT + mean_dice_TC + mean_dice_ET) / 3

        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"WT: {mean_dice_WT:.4f} | TC: {mean_dice_TC:.4f} | ET: {mean_dice_ET:.4f} | "
              f"Avg Dice: {mean_dice:.4f}")
        
        # Save best model
        if mean_dice > best_dice:
            best_dice = mean_dice
            torch.save(model.module.state_dict(), 'best_model.pth')
            print(f"Saved new best model with Dice: {best_dice:.4f}")
        
        scheduler.step(mean_dice)
    
    print(f"Training complete. Best Dice: {best_dice:.4f}")

if __name__ == "__main__":
    data_dir = "/home/hti/nandhish/BRATS-3D-UNet/data/" 
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    train_model(data_dir, epochs=30, batch_size=2, patch_size=(128, 128, 128))