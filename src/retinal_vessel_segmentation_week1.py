
# ============================================================
# WEEK 1 — Dataset Setup, Exploration & Baseline U-Net
# Retinal Blood Vessel Segmentation | FIVES Dataset
# ============================================================

# ── CELL 1: Install & Setup ──────────────────────────────────
!pip install kaggle segmentation-models-pytorch albumentations -q

import os, json
os.makedirs('/root/.kaggle', exist_ok=True)

# Kaggle credentials
kaggle_creds = {"username": "karthikeya013", "key": "KGAT_786d7e5ae8c3b6f101082f9ee4b95eb8"}
with open('/root/.kaggle/kaggle.json', 'w') as f:
    json.dump(kaggle_creds, f)
os.chmod('/root/.kaggle/kaggle.json', 0o600)
print("✅ Kaggle credentials saved")

# ── CELL 2: Download FIVES Dataset ──────────────────────────
!kaggle datasets download -d paultimothymooney/fives-a-fundus-image-dataset-for-ai-based -p /content/fives --unzip -q
print("✅ Dataset downloaded")

import os
for root, dirs, files in os.walk('/content/fives'):
    level = root.replace('/content/fives', '').count(os.sep)
    indent = ' ' * 2 * level
    print(f'{indent}{os.path.basename(root)}/')
    if level < 2:
        subindent = ' ' * 2 * (level + 1)
        for f in files[:3]:
            print(f'{subindent}{f}')

# ── CELL 3: Imports ──────────────────────────────────────────
import os, glob, re, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from PIL import Image
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ Using device: {device}")

# ── CELL 4: Task 1 - Build Dataset CSV ──────────────────────
# Find image and mask folders automatically
fives_root = '/content/fives'

image_paths = sorted(glob.glob(f'{fives_root}/**/Original/*.png', recursive=True) +
                     glob.glob(f'{fives_root}/**/Original/*.jpg', recursive=True))
mask_paths  = sorted(glob.glob(f'{fives_root}/**/*round truth*/*.png', recursive=True) +
                     glob.glob(f'{fives_root}/**/Mask*/*.png', recursive=True))

print(f"Found {len(image_paths)} images and {len(mask_paths)} masks")

# Build a paired dataframe
records = []
for img_path in image_paths:
    img_name = Path(img_path).stem
    # find matching mask by filename
    matching = [m for m in mask_paths if Path(m).stem == img_name]
    if matching:
        records.append({
            'image_path': img_path,
            'mask_path':  matching[0],
            'image_name': img_name,
            'split':      'train' if 'train' in img_path.lower() else 'test'
        })

df = pd.DataFrame(records)
print(f"\n📊 Dataset Summary:")
print(f"  Total paired samples: {len(df)}")
print(f"  Train: {len(df[df.split=='train'])}")
print(f"  Test:  {len(df[df.split=='test'])}")
df.to_csv('/content/fives_dataset.csv', index=False)
print("\n✅ Saved to /content/fives_dataset.csv")
df.head()

# ── CELL 5: Task 1 - Visualize 6 Random Image-Mask Pairs ────
fig, axes = plt.subplots(6, 2, figsize=(10, 24))
fig.suptitle('WEEK 1 – Task 1: Random Image–Mask Pairs (FIVES Dataset)', 
             fontsize=14, fontweight='bold', y=1.01)

sample_rows = df.sample(6, random_state=42).reset_index(drop=True)
for i, row in sample_rows.iterrows():
    img  = cv2.cvtColor(cv2.imread(row['image_path']), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(row['mask_path'], cv2.IMREAD_GRAYSCALE)
    
    axes[i, 0].imshow(img)
    axes[i, 0].set_title(f'Image: {row["image_name"]}', fontsize=9)
    axes[i, 0].axis('off')
    
    axes[i, 1].imshow(mask, cmap='gray')
    axes[i, 1].set_title('Vessel Mask', fontsize=9)
    axes[i, 1].axis('off')

plt.tight_layout()
plt.savefig('/content/week1_task1_visualization.png', dpi=100, bbox_inches='tight')
plt.show()
print("✅ Saved visualization")

# ── CELL 6: Task 2 - Preprocessing Pipeline ─────────────────
IMG_SIZE = 512   # Change to 256 if running out of memory

def preprocess_image(img_path, size=IMG_SIZE):
    """Load, resize, normalize image."""
    img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    original = img.copy()
    img = cv2.resize(img, (size, size))
    img = img.astype(np.float32) / 255.0  # Normalize to [0,1]
    return original, img

def preprocess_mask(mask_path, size=IMG_SIZE):
    """Load, resize, binarize mask."""
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    original = mask.copy()
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 127).astype(np.float32)  # Binarize
    return original, mask

def apply_clahe(img_rgb):
    """Apply CLAHE to L channel of LAB color space."""
    lab = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    lab[:,:,0] = clahe.apply(lab[:,:,0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    return enhanced

# Show before / after preprocessing
sample = df.sample(1, random_state=7).iloc[0]
orig_img, proc_img  = preprocess_image(sample['image_path'])
orig_mask, proc_mask = preprocess_mask(sample['mask_path'])
clahe_img = apply_clahe(proc_img)

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle('WEEK 1 – Task 2: Preprocessing Pipeline', fontsize=14, fontweight='bold')

axes[0,0].imshow(orig_img);   axes[0,0].set_title(f'Original Image\n{orig_img.shape}');              axes[0,0].axis('off')
axes[0,1].imshow(proc_img);   axes[0,1].set_title(f'Resized+Normalized\n{proc_img.shape} float32');  axes[0,1].axis('off')
axes[0,2].imshow(clahe_img);  axes[0,2].set_title('CLAHE Enhanced\n(Optional)');                     axes[0,2].axis('off')
axes[0,3].imshow(proc_img - clahe_img + 0.5, cmap='seismic')
axes[0,3].set_title('Diff (CLAHE - Original)');                                                      axes[0,3].axis('off')

axes[1,0].imshow(orig_mask, cmap='gray');  axes[1,0].set_title(f'Original Mask\n{orig_mask.shape}');  axes[1,0].axis('off')
axes[1,1].imshow(proc_mask, cmap='gray');  axes[1,1].set_title(f'Binarized Mask\n{proc_mask.shape}'); axes[1,1].axis('off')
axes[1,2].hist(proc_mask.flatten(), bins=3, color='steelblue', edgecolor='k')
axes[1,2].set_title('Mask pixel distribution\n(should be 0s and 1s only)')
axes[1,3].text(0.1, 0.5,
               f"Input tensor shape:  (3, {IMG_SIZE}, {IMG_SIZE})\n"
               f"Output tensor shape: (1, {IMG_SIZE}, {IMG_SIZE})\n"
               f"Image dtype: float32 [0,1]\n"
               f"Mask dtype:  float32 {{0,1}}\n"
               f"Vessel pixel %: {proc_mask.mean()*100:.2f}%",
               transform=axes[1,3].transAxes, fontsize=11, va='center',
               bbox=dict(boxstyle='round', facecolor='lightyellow'))
axes[1,3].axis('off')

plt.tight_layout()
plt.savefig('/content/week1_task2_preprocessing.png', dpi=100, bbox_inches='tight')
plt.show()
print(f"✅ Final input tensor shape:  (3, {IMG_SIZE}, {IMG_SIZE})")
print(f"✅ Final output tensor shape: (1, {IMG_SIZE}, {IMG_SIZE})")

# ── CELL 7: Dataset Class ─────────────────────────────────────
class FIVESDataset(Dataset):
    def __init__(self, df, img_size=IMG_SIZE, augment=False):
        self.df = df.reset_index(drop=True)
        self.img_size = img_size
        if augment:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.3),
                A.RandomRotate90(p=0.5),
                A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
                ToTensorV2()
            ])

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row  = self.df.iloc[idx]
        img  = cv2.cvtColor(cv2.imread(row['image_path']), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(row['mask_path'], cv2.IMREAD_GRAYSCALE)
        img  = cv2.resize(img,  (self.img_size, self.img_size))
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 127).astype(np.float32)
        aug  = self.transform(image=img, mask=mask)
        return aug['image'], aug['mask'].unsqueeze(0)

# ── CELL 8: Split and create DataLoaders ────────────────────
train_df = df[df.split == 'train'].reset_index(drop=True)
test_df  = df[df.split == 'test'].reset_index(drop=True)

train_df, val_df = train_test_split(train_df, test_size=0.176, random_state=42)
# 0.176 of 85% train ≈ 15% of total

BATCH = 4 if IMG_SIZE == 512 else 8

train_loader = DataLoader(FIVESDataset(train_df, augment=False), batch_size=BATCH, shuffle=True,  num_workers=2)
val_loader   = DataLoader(FIVESDataset(val_df,   augment=False), batch_size=BATCH, shuffle=False, num_workers=2)
test_loader  = DataLoader(FIVESDataset(test_df,  augment=False), batch_size=BATCH, shuffle=False, num_workers=2)

print(f"✅ Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

# ── CELL 9: Task 3 - U-Net Architecture ─────────────────────
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.net(x)

class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, features=[64,128,256,512]):
        super().__init__()
        self.downs, self.ups = nn.ModuleList(), nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)

        ch = in_ch
        for f in features:
            self.downs.append(DoubleConv(ch, f)); ch = f

        self.bottleneck = DoubleConv(features[-1], features[-1]*2)

        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(f*2, f, 2, 2))
            self.ups.append(DoubleConv(f*2, f))

        self.final = nn.Conv2d(features[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x); skips.append(x); x = self.pool(x)
        x = self.bottleneck(x)
        skips = skips[::-1]
        for i in range(0, len(self.ups), 2):
            x = self.ups[i](x)
            s = skips[i//2]
            if x.shape != s.shape:
                x = torch.nn.functional.interpolate(x, size=s.shape[2:])
            x = self.ups[i+1](torch.cat([s, x], dim=1))
        return self.final(x)

model = UNet().to(device)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"✅ U-Net built | Parameters: {total_params:,}")

# ── CELL 10: Metrics ─────────────────────────────────────────
def dice_score(pred, target, thresh=0.5, eps=1e-7):
    pred   = (torch.sigmoid(pred) > thresh).float()
    inter  = (pred * target).sum(dim=(1,2,3))
    return ((2 * inter) / (pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) + eps)).mean().item()

def iou_score(pred, target, thresh=0.5, eps=1e-7):
    pred  = (torch.sigmoid(pred) > thresh).float()
    inter = (pred * target).sum(dim=(1,2,3))
    union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) - inter
    return (inter / (union + eps)).mean().item()

def precision_recall(pred, target, thresh=0.5, eps=1e-7):
    pred   = (torch.sigmoid(pred) > thresh).float()
    tp = (pred * target).sum(dim=(1,2,3))
    prec = (tp / (pred.sum(dim=(1,2,3)) + eps)).mean().item()
    rec  = (tp / (target.sum(dim=(1,2,3)) + eps)).mean().item()
    return prec, rec

# ── CELL 11: Task 3 - Training (Baseline BCE) ───────────────
EPOCHS = 20
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

history = {'train_loss': [], 'val_dice': [], 'val_iou': []}

for epoch in range(1, EPOCHS+1):
    model.train(); train_loss = 0
    for imgs, masks in train_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        preds = model(imgs)
        loss  = criterion(preds, masks)
        loss.backward(); optimizer.step()
        train_loss += loss.item()

    model.eval(); val_dice = val_iou = 0
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model(imgs)
            val_dice += dice_score(preds, masks)
            val_iou  += iou_score(preds, masks)

    history['train_loss'].append(train_loss / len(train_loader))
    history['val_dice'].append(val_dice / len(val_loader))
    history['val_iou'].append(val_iou / len(val_loader))

    if epoch % 5 == 0:
        print(f"Epoch {epoch:02d}/{EPOCHS} | Loss: {history['train_loss'][-1]:.4f} | "
              f"Dice: {history['val_dice'][-1]:.4f} | IoU: {history['val_iou'][-1]:.4f}")

torch.save(model.state_dict(), '/content/unet_baseline.pth')
print("✅ Baseline model saved")

# ── CELL 12: Plot Training Curves ───────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('WEEK 1 – Task 3: Baseline U-Net Training Curves', fontsize=14, fontweight='bold')

ax1.plot(history['train_loss'], 'b-o', markersize=4, label='Train Loss (BCE)')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.set_title('Training Loss')
ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(history['val_dice'], 'g-o', markersize=4, label='Val Dice')
ax2.plot(history['val_iou'],  'r-s', markersize=4, label='Val IoU')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Score'); ax2.set_title('Validation Metrics')
ax2.legend(); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/content/week1_task3_training_curves.png', dpi=100, bbox_inches='tight')
plt.show()

# ── CELL 13: Baseline Test Metrics ──────────────────────────
model.eval()
test_dice = test_iou = test_prec = test_rec = 0
with torch.no_grad():
    for imgs, masks in test_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model(imgs)
        test_dice += dice_score(preds, masks)
        test_iou  += iou_score(preds, masks)
        p, r       = precision_recall(preds, masks)
        test_prec += p; test_rec += r

n = len(test_loader)
baseline_results = {
    'Model': 'Baseline U-Net (BCE)',
    'Dice':      round(test_dice/n, 4),
    'IoU':       round(test_iou/n,  4),
    'Precision': round(test_prec/n, 4),
    'Recall':    round(test_rec/n,  4)
}
print("\n📊 WEEK 1 — Baseline Test Results:")
print(pd.DataFrame([baseline_results]).to_string(index=False))
