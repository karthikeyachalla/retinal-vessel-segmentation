
# ============================================================
# WEEK 2 — Improvements: Better Loss, Augmentation, LR Scheduling
# ============================================================

# ── CELL 14: Improved Loss (BCE + Dice) ─────────────────────
class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, eps=1e-7):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.eps = eps

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        pred_sig = torch.sigmoid(pred)
        inter    = (pred_sig * target).sum(dim=(1,2,3))
        dice_l   = 1 - (2*inter + self.eps) / (pred_sig.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3)) + self.eps)
        return self.bce_weight * bce_loss + (1 - self.bce_weight) * dice_l.mean()

# ── CELL 15: Dataset with Augmentation ──────────────────────
class FIVESDatasetAug(FIVESDataset):
    """Extends FIVESDataset with stronger augmentation."""
    def __init__(self, df, img_size=IMG_SIZE):
        super().__init__(df, img_size, augment=False)
        self.transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
            A.GaussianBlur(blur_limit=(3,5), p=0.2),
            A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
            ToTensorV2()
        ])

# ── CELL 16: Train Improved Model ───────────────────────────
model_improved = UNet().to(device)
criterion_improved = BCEDiceLoss(bce_weight=0.5)
optimizer_improved = optim.Adam(model_improved.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer_improved, T_max=EPOCHS, eta_min=1e-6)

train_loader_aug = DataLoader(FIVESDatasetAug(train_df), batch_size=BATCH, shuffle=True, num_workers=2)

history_imp = {'train_loss': [], 'val_dice': [], 'val_iou': []}

for epoch in range(1, EPOCHS+1):
    model_improved.train(); train_loss = 0
    for imgs, masks in train_loader_aug:
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer_improved.zero_grad()
        preds = model_improved(imgs)
        loss  = criterion_improved(preds, masks)
        loss.backward(); optimizer_improved.step()
        train_loss += loss.item()

    scheduler.step()

    model_improved.eval(); val_dice = val_iou = 0
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            preds = model_improved(imgs)
            val_dice += dice_score(preds, masks)
            val_iou  += iou_score(preds, masks)

    history_imp['train_loss'].append(train_loss / len(train_loader_aug))
    history_imp['val_dice'].append(val_dice / len(val_loader))
    history_imp['val_iou'].append(val_iou / len(val_loader))

    if epoch % 5 == 0:
        lr_now = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch:02d}/{EPOCHS} | Loss: {history_imp['train_loss'][-1]:.4f} | "
              f"Dice: {history_imp['val_dice'][-1]:.4f} | IoU: {history_imp['val_iou'][-1]:.4f} | LR: {lr_now:.6f}")

torch.save(model_improved.state_dict(), '/content/unet_improved.pth')
print("✅ Improved model saved")

# ── CELL 17: Plot Improved Curves ───────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('WEEK 2 – Task 4: Improved U-Net Training Curves', fontsize=14, fontweight='bold')

ax1.plot(history['train_loss'],     'b--o', markersize=4, label='Baseline (BCE)')
ax1.plot(history_imp['train_loss'], 'r-o',  markersize=4, label='Improved (BCE+Dice+Aug+LR)')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.set_title('Training Loss Comparison')
ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(history['val_dice'],     'b--o', markersize=4, label='Baseline Dice')
ax2.plot(history_imp['val_dice'], 'r-o',  markersize=4, label='Improved Dice')
ax2.plot(history['val_iou'],      'g--s', markersize=4, label='Baseline IoU')
ax2.plot(history_imp['val_iou'],  'm-s',  markersize=4, label='Improved IoU')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Score'); ax2.set_title('Validation Metrics Comparison')
ax2.legend(); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/content/week2_task4_training_curves.png', dpi=100, bbox_inches='tight')
plt.show()

# ── CELL 18: Comparison Table ───────────────────────────────
model_improved.eval()
test_dice2 = test_iou2 = test_prec2 = test_rec2 = 0
with torch.no_grad():
    for imgs, masks in test_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model_improved(imgs)
        test_dice2 += dice_score(preds, masks)
        test_iou2  += iou_score(preds, masks)
        p, r        = precision_recall(preds, masks)
        test_prec2 += p; test_rec2 += r

n = len(test_loader)
improved_results = {
    'Model': 'Improved U-Net (BCE+Dice+Aug+LR)',
    'Dice':      round(test_dice2/n, 4),
    'IoU':       round(test_iou2/n,  4),
    'Precision': round(test_prec2/n, 4),
    'Recall':    round(test_rec2/n,  4)
}

comparison_df = pd.DataFrame([baseline_results, improved_results])
print("\n📊 WEEK 2 — Baseline vs Improved Comparison:")
print(comparison_df.to_string(index=False))

# Visual comparison table
fig, ax = plt.subplots(figsize=(10, 3))
ax.axis('off')
tbl = ax.table(cellText=comparison_df.values, colLabels=comparison_df.columns,
               cellLoc='center', loc='center',
               colColours=['#4a90d9']*len(comparison_df.columns))
tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1, 2)
plt.title('WEEK 2 – Task 4: Baseline vs Improved Results', fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('/content/week2_task4_comparison_table.png', dpi=100, bbox_inches='tight')
plt.show()
