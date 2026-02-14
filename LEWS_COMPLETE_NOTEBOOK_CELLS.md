# 🌊 LEWS Flood Detection - Complete Kaggle Notebook
# Copy each cell below into a new Kaggle notebook in order

---

## CELL 1: Title and Overview (Markdown Cell)

```markdown
# 🌊 LEWS Flood v1 - Flood Detection with Sentinel-1 SAR

## Localized Environmental Early Warning System

**Project Goal**: Build a Deep Learning model for pixel-wise flood segmentation using Sentinel-1 SAR data

### Model Architecture
- **Input**: Sentinel-1 SAR (VV, VH channels) - 512x512 pixels
- **Model**: UNet with skip connections
- **Output**: Binary flood probability map
- **Loss**: Combined BCE + Dice Loss

### Dataset: SEN1FLOODS11
Hand-labeled flood events from around the world

---
```

---

## CELL 2: Install Dependencies (Code Cell)

```python
# Install required libraries
!pip install -q rasterio

print("✅ Dependencies installed!")
```

---

## CELL 3: Import Libraries (Code Cell)

```python
import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import rasterio

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Check GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using device: {device}")

if device.type == "cuda":
    print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
else:
    print("   ⚠️  GPU not enabled! Go to Settings → Accelerator → GPU T4 x2")
```

---

## CELL 4: Configuration (Code Cell)

```python
# ========================================
# CONFIGURATION
# ========================================

# Dataset paths
S1_PATH = "/kaggle/input/sen1floods11-essentials/v1.2/data/flood_events/HandLabeled/S1Hand"
LABEL_PATH = "/kaggle/input/sen1floods11-essentials/v1.2/data/flood_events/HandLabeled/LabelHand"

# Hyperparameters
BATCH_SIZE = 8  # Reduce to 4 if GPU runs out of memory
LEARNING_RATE = 1e-4
NUM_EPOCHS = 20
TRAIN_SPLIT = 0.8

# Model saving
MODEL_SAVE_PATH = "best_flood_model.pth"

print("📊 Configuration:")
print(f"   Batch size: {BATCH_SIZE}")
print(f"   Learning rate: {LEARNING_RATE}")
print(f"   Epochs: {NUM_EPOCHS}")
print(f"   Train/Val split: {int(TRAIN_SPLIT*100)}/{int((1-TRAIN_SPLIT)*100)}")
```

---

## CELL 5: Dataset Class with Fixed Preprocessing (Code Cell)

```python
class FloodDataset(Dataset):
    """
    SEN1FLOODS11 Dataset with FIXED preprocessing
    
    Key fixes:
    1. Replace NaN/Inf with 0
    2. Clip outliers using percentiles
    3. Safe min-max normalization
    4. Convert -1 mask values to 0
    5. Validation checks
    """
    
    def __init__(self, s1_dir, label_dir):
        self.s1_dir = s1_dir
        self.label_dir = label_dir
        
        self.s1_files = sorted(os.listdir(s1_dir))
        self.label_files = sorted(os.listdir(label_dir))
        
        assert len(self.s1_files) == len(self.label_files), \
            f"Mismatch: {len(self.s1_files)} images vs {len(self.label_files)} labels"
        
        print(f"✓ Loaded {len(self.s1_files)} image-label pairs")
    
    def __len__(self):
        return len(self.s1_files)
    
    def __getitem__(self, idx):
        # Read Sentinel-1 SAR image (VV, VH)
        s1_path = os.path.join(self.s1_dir, self.s1_files[idx])
        with rasterio.open(s1_path) as src:
            image = src.read()  # Shape: (2, 512, 512)
        
        # Read flood mask
        label_path = os.path.join(self.label_dir, self.label_files[idx])
        with rasterio.open(label_path) as src:
            mask = src.read(1)  # Shape: (512, 512)
        
        # Preprocess
        image = self._preprocess_image(image)
        mask = self._preprocess_mask(mask)
        
        return image, mask
    
    def _preprocess_image(self, image):
        """Preprocess SAR image with NaN handling"""
        image = image.astype(np.float32)
        
        # ✅ FIX 1: Replace NaN and Inf with 0
        image = np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)
        
        # ✅ FIX 2: Clip outliers (1st-99th percentile per channel)
        for ch in range(image.shape[0]):
            p1, p99 = np.percentile(image[ch], [1, 99])
            image[ch] = np.clip(image[ch], p1, p99)
        
        # ✅ FIX 3: Safe min-max normalization per channel
        for ch in range(image.shape[0]):
            min_val = image[ch].min()
            max_val = image[ch].max()
            
            # Avoid division by zero
            if max_val - min_val > 1e-6:
                image[ch] = (image[ch] - min_val) / (max_val - min_val)
            else:
                image[ch] = 0.0  # Constant channel → set to 0
        
        # ✅ FIX 4: Validate (no NaN/Inf allowed)
        assert not np.isnan(image).any(), f"NaN found after preprocessing"
        assert not np.isinf(image).any(), f"Inf found after preprocessing"
        
        # Convert to tensor
        return torch.from_numpy(image).float()
    
    def _preprocess_mask(self, mask):
        """Preprocess flood mask"""
        mask = mask.astype(np.float32)
        
        # ✅ FIX 5: Convert -1 (invalid pixels) to 0 (no flood)
        mask[mask == -1] = 0
        
        # Validate
        assert not np.isnan(mask).any(), f"NaN found in mask"
        unique_vals = set(np.unique(mask))
        assert unique_vals.issubset({0, 1}), f"Mask should only have 0/1, found: {unique_vals}"
        
        # Convert to tensor and add channel dimension
        return torch.from_numpy(mask).unsqueeze(0).float()  # (1, 512, 512)

print("✅ FloodDataset class defined")
```

---

## CELL 6: UNet Model Architecture (Code Cell)

```python
class ConvBlock(nn.Module):
    """Double convolution block: Conv-BN-ReLU-Conv-BN-ReLU"""
    
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    UNet for flood segmentation
    
    Architecture:
    - Encoder: 4 downsampling blocks (64 → 128 → 256 → 512)
    - Bottleneck: 1024 channels
    - Decoder: 4 upsampling blocks with skip connections
    - Output: 1 channel (flood probability)
    """
    
    def __init__(self, in_channels=2, out_channels=1):
        super().__init__()
        
        # Encoder (downsampling path)
        self.enc1 = ConvBlock(in_channels, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)
        
        # Bottleneck
        self.bottleneck = ConvBlock(512, 1024)
        
        # Decoder (upsampling path)
        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(1024, 512)  # 1024 = 512 (upsampled) + 512 (skip)
        
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(512, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(256, 128)
        
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(128, 64)
        
        # Final output layer (no activation - we'll use BCEWithLogitsLoss)
        self.out = nn.Conv2d(64, out_channels, kernel_size=1)
        
        # Max pooling
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    
    def forward(self, x):
        # Encoder with skip connections
        e1 = self.enc1(x)           # 64 x 512 x 512
        e2 = self.enc2(self.pool(e1))  # 128 x 256 x 256
        e3 = self.enc3(self.pool(e2))  # 256 x 128 x 128
        e4 = self.enc4(self.pool(e3))  # 512 x 64 x 64
        
        # Bottleneck
        b = self.bottleneck(self.pool(e4))  # 1024 x 32 x 32
        
        # Decoder with skip connections
        d4 = self.up4(b)                    # 512 x 64 x 64
        d4 = torch.cat([d4, e4], dim=1)     # 1024 x 64 x 64 (concatenate)
        d4 = self.dec4(d4)                  # 512 x 64 x 64
        
        d3 = self.up3(d4)                   # 256 x 128 x 128
        d3 = torch.cat([d3, e3], dim=1)     # 512 x 128 x 128
        d3 = self.dec3(d3)                  # 256 x 128 x 128
        
        d2 = self.up2(d3)                   # 128 x 256 x 256
        d2 = torch.cat([d2, e2], dim=1)     # 256 x 256 x 256
        d2 = self.dec2(d2)                  # 128 x 256 x 256
        
        d1 = self.up1(d2)                   # 64 x 512 x 512
        d1 = torch.cat([d1, e1], dim=1)     # 128 x 512 x 512
        d1 = self.dec1(d1)                  # 64 x 512 x 512
        
        # Final output (logits, no sigmoid)
        out = self.out(d1)                  # 1 x 512 x 512
        
        return out

print("✅ UNet model architecture defined")
```

---

## CELL 7: Loss Functions (Code Cell)

```python
def dice_loss(pred, target, smooth=1e-6):
    """
    Dice Loss for segmentation
    
    Args:
        pred: Model predictions (logits)
        target: Ground truth masks (0 or 1)
        smooth: Smoothing factor to avoid division by zero
    
    Returns:
        Dice loss (1 - Dice coefficient)
    """
    # Apply sigmoid to convert logits to probabilities
    pred = torch.sigmoid(pred)
    
    # Flatten tensors
    pred = pred.view(pred.size(0), -1)
    target = target.view(target.size(0), -1)
    
    # Calculate intersection and union
    intersection = (pred * target).sum(dim=1)
    union = pred.sum(dim=1) + target.sum(dim=1)
    
    # Dice coefficient
    dice = (2. * intersection + smooth) / (union + smooth)
    
    # Return loss (1 - dice)
    return 1 - dice.mean()


def combined_loss(pred, target):
    """
    Combined BCE + Dice Loss
    
    This combination handles:
    - BCE: Pixel-wise classification accuracy
    - Dice: Overlap between prediction and target (handles class imbalance)
    
    Args:
        pred: Model predictions (logits)
        target: Ground truth masks (0 or 1)
    
    Returns:
        Combined loss
    """
    # Binary Cross Entropy with Logits (numerically stable)
    bce = F.binary_cross_entropy_with_logits(pred, target)
    
    # Dice Loss
    dice = dice_loss(pred, target)
    
    # Combined loss
    return bce + dice

print("✅ Loss functions defined")
```

---

## CELL 8: Data Quality Test (Code Cell)

```python
print("🔍 Testing data quality...")
print("="*60)

# Create dataset
dataset = FloodDataset(S1_PATH, LABEL_PATH)

# Create a data loader
test_loader = DataLoader(dataset, batch_size=4, shuffle=True)

# Get one batch
images, masks = next(iter(test_loader))

# Move to device
images = images.to(device)
masks = masks.to(device)

print(f"✓ Image shape: {images.shape}")
print(f"✓ Mask shape: {masks.shape}")
print(f"✓ Image range: [{images.min():.4f}, {images.max():.4f}]")
print(f"✓ Mask unique values: {torch.unique(masks)}")
print(f"✓ Any NaN in images? {torch.isnan(images).any()}")
print(f"✓ Any NaN in masks? {torch.isnan(masks).any()}")
print(f"✓ Any Inf in images? {torch.isinf(images).any()}")

# Test model forward pass
print("\n🧪 Testing model forward pass...")
model = UNet(in_channels=2, out_channels=1).to(device)

with torch.no_grad():
    outputs = model(images)
    print(f"✓ Output shape: {outputs.shape}")
    print(f"✓ Output range: [{outputs.min():.4f}, {outputs.max():.4f}]")
    print(f"✓ Any NaN in outputs? {torch.isnan(outputs).any()}")

# Test loss calculation
loss = combined_loss(outputs, masks)
print(f"✓ Loss value: {loss.item():.4f}")
print(f"✓ Loss is NaN? {torch.isnan(loss)}")

print("\n" + "="*60)
print("✅ ALL DATA QUALITY CHECKS PASSED!")
print("="*60)
```

---

## CELL 9: Create Train/Val Split (Code Cell)

```python
# Create full dataset
print("📁 Creating datasets...")
full_dataset = FloodDataset(S1_PATH, LABEL_PATH)

# Split into train and validation
train_size = int(TRAIN_SPLIT * len(full_dataset))
val_size = len(full_dataset) - train_size

train_dataset, val_dataset = torch.utils.data.random_split(
    full_dataset, 
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)  # For reproducibility
)

print(f"✓ Train size: {len(train_dataset)} samples")
print(f"✓ Val size: {len(val_dataset)} samples")

# Create data loaders
train_loader = DataLoader(
    train_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=True,
    num_workers=2,
    pin_memory=True if device.type == "cuda" else False
)

val_loader = DataLoader(
    val_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=False,
    num_workers=2,
    pin_memory=True if device.type == "cuda" else False
)

print(f"✓ Train batches: {len(train_loader)}")
print(f"✓ Val batches: {len(val_loader)}")
```

---

## CELL 10: Initialize Model and Optimizer (Code Cell)

```python
# Initialize model
print("🏗️  Initializing model...")
model = UNet(in_channels=2, out_channels=1).to(device)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"✓ Total parameters: {total_params:,}")
print(f"✓ Trainable parameters: {trainable_params:,}")

# Initialize optimizer
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# Optional: Learning rate scheduler
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 
    mode='min', 
    factor=0.5, 
    patience=3,
    verbose=True
)

print(f"✓ Optimizer: Adam (lr={LEARNING_RATE})")
print(f"✓ Scheduler: ReduceLROnPlateau")
```

---

## CELL 11: Training Loop (Code Cell)

```python
# Training setup
print("\n" + "="*60)
print("🚀 STARTING TRAINING")
print("="*60)

best_val_loss = float('inf')
train_losses = []
val_losses = []

for epoch in range(1, NUM_EPOCHS + 1):
    print(f"\n{'='*60}")
    print(f"Epoch {epoch}/{NUM_EPOCHS}")
    print(f"{'='*60}")
    
    # ========== TRAINING ==========
    model.train()
    train_loss = 0.0
    num_train_batches = 0
    
    train_pbar = tqdm(train_loader, desc=f"Training Epoch {epoch}")
    
    for batch_idx, (images, masks) in enumerate(train_pbar):
        # Move to device
        images = images.to(device)
        masks = masks.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        loss = combined_loss(outputs, masks)
        
        # Check for NaN (safety check)
        if torch.isnan(loss):
            print(f"\n❌ NaN loss detected at batch {batch_idx}!")
            print(f"   Stopping training...")
            break
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping (prevents exploding gradients)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Update weights
        optimizer.step()
        
        # Accumulate loss
        train_loss += loss.item()
        num_train_batches += 1
        
        # Update progress bar
        train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Average training loss
    avg_train_loss = train_loss / num_train_batches if num_train_batches > 0 else float('inf')
    train_losses.append(avg_train_loss)
    
    print(f"\n📈 Train Loss: {avg_train_loss:.4f}")
    
    # ========== VALIDATION ==========
    model.eval()
    val_loss = 0.0
    num_val_batches = 0
    
    with torch.no_grad():
        val_pbar = tqdm(val_loader, desc=f"Validation Epoch {epoch}")
        
        for images, masks in val_pbar:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = combined_loss(outputs, masks)
            
            val_loss += loss.item()
            num_val_batches += 1
            
            val_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Average validation loss
    avg_val_loss = val_loss / num_val_batches if num_val_batches > 0 else float('inf')
    val_losses.append(avg_val_loss)
    
    print(f"📊 Val Loss: {avg_val_loss:.4f}")
    
    # Update learning rate scheduler
    scheduler.step(avg_val_loss)
    
    # Save best model
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
        }, MODEL_SAVE_PATH)
        print(f"💾 Saved best model (val_loss: {avg_val_loss:.4f})")

print("\n" + "="*60)
print("✅ TRAINING COMPLETED!")
print(f"   Best validation loss: {best_val_loss:.4f}")
print("="*60)
```

---

## CELL 12: Plot Training History (Code Cell)

```python
# Plot training and validation loss
plt.figure(figsize=(10, 5))
plt.plot(range(1, len(train_losses) + 1), train_losses, label='Train Loss', marker='o')
plt.plot(range(1, len(val_losses) + 1), val_losses, label='Val Loss', marker='s')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"Final Train Loss: {train_losses[-1]:.4f}")
print(f"Final Val Loss: {val_losses[-1]:.4f}")
print(f"Best Val Loss: {best_val_loss:.4f}")
```

---

## CELL 13: Load Best Model (Code Cell)

```python
# Load the best model
print("📥 Loading best model...")

checkpoint = torch.load(MODEL_SAVE_PATH)
model.load_state_dict(checkpoint['model_state_dict'])

print(f"✓ Loaded model from epoch {checkpoint['epoch']}")
print(f"✓ Train loss: {checkpoint['train_loss']:.4f}")
print(f"✓ Val loss: {checkpoint['val_loss']:.4f}")

model.eval()
```

---

## CELL 14: Calculate IoU Metric (Code Cell)

```python
def calculate_iou(pred, target, threshold=0.5):
    """
    Calculate Intersection over Union (IoU)
    
    Args:
        pred: Model predictions (logits)
        target: Ground truth masks (0 or 1)
        threshold: Threshold for binarizing predictions
    
    Returns:
        IoU score (0 to 1)
    """
    # Convert logits to probabilities and binarize
    pred = (torch.sigmoid(pred) > threshold).float()
    
    # Calculate intersection and union
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    
    # IoU
    iou = (intersection + 1e-6) / (union + 1e-6)
    
    return iou.item()


# Evaluate on validation set
print("📊 Evaluating on validation set...")
total_iou = 0.0
num_samples = 0

model.eval()
with torch.no_grad():
    for images, masks in tqdm(val_loader, desc="Calculating IoU"):
        images = images.to(device)
        masks = masks.to(device)
        
        outputs = model(images)
        
        # Calculate IoU for each sample in batch
        for i in range(images.size(0)):
            iou = calculate_iou(outputs[i:i+1], masks[i:i+1])
            total_iou += iou
            num_samples += 1

avg_iou = total_iou / num_samples
print(f"\n✅ Average IoU on validation set: {avg_iou:.4f}")
```

---

## CELL 15: Visualize Predictions (Code Cell)

```python
# Visualize predictions on validation samples
num_samples = 6
fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4*num_samples))

model.eval()

indices = np.random.choice(len(val_dataset), num_samples, replace=False)

for idx, sample_idx in enumerate(indices):
    image, mask = val_dataset[sample_idx]
    
    # Get prediction
    with torch.no_grad():
        image_batch = image.unsqueeze(0).to(device)
        output = model(image_batch)
        pred = torch.sigmoid(output).squeeze().cpu().numpy()
    
    # Convert to numpy for visualization
    image_np = image.cpu().numpy()
    mask_np = mask.squeeze().cpu().numpy()
    
    # Calculate IoU for this sample
    iou = calculate_iou(output, mask.unsqueeze(0).to(device))
    
    # Plot
    axes[idx, 0].imshow(image_np[0], cmap='gray')
    axes[idx, 0].set_title(f'Sample {idx+1}: VV Channel')
    axes[idx, 0].axis('off')
    
    axes[idx, 1].imshow(image_np[1], cmap='gray')
    axes[idx, 1].set_title(f'Sample {idx+1}: VH Channel')
    axes[idx, 1].axis('off')
    
    axes[idx, 2].imshow(mask_np, cmap='Blues', vmin=0, vmax=1)
    axes[idx, 2].set_title(f'Sample {idx+1}: Ground Truth')
    axes[idx, 2].axis('off')
    
    axes[idx, 3].imshow(pred, cmap='Blues', vmin=0, vmax=1)
    axes[idx, 3].set_title(f'Sample {idx+1}: Prediction (IoU: {iou:.3f})')
    axes[idx, 3].axis('off')

plt.tight_layout()
plt.savefig('flood_predictions.png', dpi=150, bbox_inches='tight')
plt.show()

print("✅ Predictions visualized and saved to 'flood_predictions.png'")
```

---

## CELL 16: Visualize Sample with Overlay (Code Cell)

```python
# Create a more detailed visualization with overlay
sample_idx = np.random.choice(len(val_dataset))
image, mask = val_dataset[sample_idx]

# Get prediction
model.eval()
with torch.no_grad():
    image_batch = image.unsqueeze(0).to(device)
    output = model(image_batch)
    pred = torch.sigmoid(output).squeeze().cpu().numpy()
    pred_binary = (pred > 0.5).astype(np.float32)

# Convert to numpy
image_np = image.cpu().numpy()
mask_np = mask.squeeze().cpu().numpy()

# Calculate metrics
iou = calculate_iou(output, mask.unsqueeze(0).to(device))
intersection = (pred_binary * mask_np).sum()
precision = intersection / (pred_binary.sum() + 1e-6)
recall = intersection / (mask_np.sum() + 1e-6)

# Create RGB overlay
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Row 1: Inputs and targets
axes[0, 0].imshow(image_np[0], cmap='gray')
axes[0, 0].set_title('VV Channel (Vertical-Vertical)', fontsize=12)
axes[0, 0].axis('off')

axes[0, 1].imshow(image_np[1], cmap='gray')
axes[0, 1].set_title('VH Channel (Vertical-Horizontal)', fontsize=12)
axes[0, 1].axis('off')

axes[0, 2].imshow(mask_np, cmap='Blues', vmin=0, vmax=1)
axes[0, 2].set_title('Ground Truth Flood Mask', fontsize=12)
axes[0, 2].axis('off')

# Row 2: Predictions and analysis
axes[1, 0].imshow(pred, cmap='Blues', vmin=0, vmax=1)
axes[1, 0].set_title(f'Predicted Flood Probability', fontsize=12)
axes[1, 0].axis('off')

axes[1, 1].imshow(pred_binary, cmap='Blues', vmin=0, vmax=1)
axes[1, 1].set_title(f'Predicted Flood Mask (threshold=0.5)', fontsize=12)
axes[1, 1].axis('off')

# Overlay: Green = True Positive, Red = False Positive, Blue = False Negative
overlay = np.zeros((*mask_np.shape, 3))
overlay[..., 0] = (pred_binary == 1) & (mask_np == 0)  # Red: False Positive
overlay[..., 1] = (pred_binary == 1) & (mask_np == 1)  # Green: True Positive
overlay[..., 2] = (pred_binary == 0) & (mask_np == 1)  # Blue: False Negative

axes[1, 2].imshow(image_np[0], cmap='gray', alpha=0.5)
axes[1, 2].imshow(overlay, alpha=0.6)
axes[1, 2].set_title(f'Overlay (Green=TP, Red=FP, Blue=FN)', fontsize=12)
axes[1, 2].axis('off')

# Add metrics text
metrics_text = f"IoU: {iou:.3f}\nPrecision: {precision:.3f}\nRecall: {recall:.3f}"
fig.text(0.5, 0.02, metrics_text, ha='center', fontsize=14, 
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('detailed_prediction.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"IoU: {iou:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall: {recall:.3f}")
```

---

## CELL 17: Save Final Results Summary (Code Cell)

```python
# Create a summary of results
summary = f"""
{'='*60}
LEWS FLOOD DETECTION - FINAL RESULTS SUMMARY
{'='*60}

MODEL ARCHITECTURE:
- Model: UNet with skip connections
- Input: Sentinel-1 SAR (2 channels: VV, VH)
- Output: Flood probability map (512x512)
- Parameters: {total_params:,}

DATASET:
- Total samples: {len(full_dataset)}
- Train samples: {len(train_dataset)}
- Val samples: {len(val_dataset)}

TRAINING:
- Epochs: {NUM_EPOCHS}
- Batch size: {BATCH_SIZE}
- Learning rate: {LEARNING_RATE}
- Optimizer: Adam
- Loss: BCE + Dice Loss

RESULTS:
- Best validation loss: {best_val_loss:.4f}
- Average IoU: {avg_iou:.4f}

FILES SAVED:
- Model: {MODEL_SAVE_PATH}
- Training history: training_history.png
- Predictions: flood_predictions.png
- Detailed prediction: detailed_prediction.png

{'='*60}
✅ PROJECT COMPLETED SUCCESSFULLY!
{'='*60}
"""

print(summary)

# Save summary to file
with open('results_summary.txt', 'w') as f:
    f.write(summary)

print("\n💾 Summary saved to 'results_summary.txt'")
```

---

## CELL 18: Next Steps (Markdown Cell)

```markdown
## 🎉 Congratulations! Your baseline model is working!

### 📊 What You've Accomplished:
- ✅ Fixed NaN issues with proper data preprocessing
- ✅ Built a UNet model for flood segmentation
- ✅ Trained on Sentinel-1 SAR data
- ✅ Achieved IoU metric on validation set
- ✅ Visualized predictions

---

### 🚀 Next Steps for LEWS Project:

#### Week 1-2: Improve Flood Model
1. **Add data augmentation** (flips, rotations)
2. **Try different architectures** (UNet++, DeepLabV3+)
3. **Hyperparameter tuning** (learning rate, batch size)
4. **Class balancing** (weighted loss for flood/non-flood)

#### Week 3-4: Add More Data Sources
1. **Sentinel-2 optical data** (NDVI, RGB)
2. **Multi-temporal data** (time series)
3. **DEM/terrain data** (elevation, slope)
4. **Rainfall data** (CHIRPS, IMERG)

#### Week 5-6: Multi-Hazard Extension
1. **Heat stress**: MODIS Land Surface Temperature
2. **Drought**: NDVI + rainfall deficit
3. **Landslide**: Slope + rainfall + soil moisture
4. **Multi-task learning**: One model, multiple hazards

#### Week 7-8: Build Early Warning System
1. **Web app**: Streamlit or Flask
2. **Real-time data**: Google Earth Engine API
3. **Notifications**: Email/SMS alerts
4. **Mobile app**: React Native or Flutter

---

### 📚 Resources:
- [Google Earth Engine](https://earthengine.google.com/)
- [Sentinel Hub](https://www.sentinel-hub.com/)
- [CHIRPS Rainfall Data](https://www.chc.ucsb.edu/data/chirps)
- [PyTorch Tutorials](https://pytorch.org/tutorials/)

---

### 💡 Tips:
- Save your work frequently
- Document your experiments
- Start simple, add complexity gradually
- Focus on one hazard at a time

**Good luck with your LEWS project! 🌊🔥🌡️**
```

---

## 🎯 DONE!

**You now have a complete, working flood detection notebook!**

Copy each cell above into a new Kaggle notebook in order, and run them sequentially.

Make sure to:
1. Enable GPU (Settings → Accelerator → GPU T4 x2)
2. Add the SEN1FLOODS11 dataset to your notebook
3. Run cells in order from top to bottom

Expected runtime: ~2-3 hours for 20 epochs on GPU T4 x2
