
# ============================================================
# WEEK 3 — Post-processing, Thin Vessel Focus & Final Report
# ============================================================

# ── CELL 19: Task 5 - Post-processing Functions ─────────────
import scipy.ndimage as ndi

def remove_small_components(mask_binary, min_size=100):
    """Remove connected components smaller than min_size pixels."""
    labeled, n = ndi.label(mask_binary)
    sizes = ndi.sum(mask_binary, labeled, range(1, n+1))
    clean = np.zeros_like(mask_binary)
    for i, sz in enumerate(sizes):
        if sz >= min_size:
            clean[labeled == (i+1)] = 1
    return clean

def morphological_postprocess(mask_binary, kernel_size=3):
    """Apply closing then opening to smooth vessel edges."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    closed = cv2.morphologyEx(mask_binary.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN,  kernel)
    return opened.astype(np.float32)

def full_postprocess(pred_logit, thresh=0.5, min_size=150, kernel_size=3):
    """Full post-processing pipeline."""
    pred_prob = torch.sigmoid(pred_logit).squeeze().cpu().numpy()
    pred_bin  = (pred_prob > thresh).astype(np.float32)
    cleaned   = remove_small_components(pred_bin, min_size)
    smoothed  = morphological_postprocess(cleaned, kernel_size)
    return pred_bin, smoothed

# ── CELL 20: Task 5 - Metrics Before/After Post-proc ────────
def compute_all_metrics(preds_bin, targets_np, eps=1e-7):
    """Compute dice, iou, precision, recall for numpy arrays."""
    inter = (preds_bin * targets_np).sum()
    dice  = (2*inter + eps) / (preds_bin.sum() + targets_np.sum() + eps)
    union = preds_bin.sum() + targets_np.sum() - inter
    iou   = (inter + eps) / (union + eps)
    prec  = (inter + eps) / (preds_bin.sum() + eps)
    rec   = (inter + eps) / (targets_np.sum() + eps)
    return dice, iou, prec, rec

model_improved.eval()
before_metrics = {'Dice':[], 'IoU':[], 'Precision':[], 'Recall':[]}
after_metrics  = {'Dice':[], 'IoU':[], 'Precision':[], 'Recall':[]}

with torch.no_grad():
    for imgs, masks in test_loader:
        imgs  = imgs.to(device)
        preds = model_improved(imgs)
        for i in range(preds.shape[0]):
            pred_raw, pred_post = full_postprocess(preds[i])
            target = masks[i].squeeze().numpy()

            d,iou,p,r = compute_all_metrics(pred_raw, target)
            before_metrics['Dice'].append(d); before_metrics['IoU'].append(iou)
            before_metrics['Precision'].append(p); before_metrics['Recall'].append(r)

            d,iou,p,r = compute_all_metrics(pred_post, target)
            after_metrics['Dice'].append(d); after_metrics['IoU'].append(iou)
            after_metrics['Precision'].append(p); after_metrics['Recall'].append(r)

pre_row  = {k: round(float(np.mean(v)), 4) for k,v in before_metrics.items()}
post_row = {k: round(float(np.mean(v)), 4) for k,v in after_metrics.items()}
pre_row['Stage'] = 'Before Post-processing'
post_row['Stage'] = 'After Post-processing'

postproc_df = pd.DataFrame([pre_row, post_row])[['Stage','Dice','IoU','Precision','Recall']]
print("\n📊 WEEK 3 – Task 5: Post-processing Effect:")
print(postproc_df.to_string(index=False))

# Plot table
fig, ax = plt.subplots(figsize=(11, 3))
ax.axis('off')
tbl = ax.table(cellText=postproc_df.values, colLabels=postproc_df.columns,
               cellLoc='center', loc='center',
               colColours=['#2ecc71']*len(postproc_df.columns))
tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1, 2)
plt.title('WEEK 3 – Task 5: Before vs After Post-processing', fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('/content/week3_task5_postproc_table.png', dpi=100, bbox_inches='tight')
plt.show()

# ── CELL 21: Task 5 - 6 Difficult Case Visualizations ───────
# Select 6 test images with lowest raw Dice (hardest cases)
case_scores = []
model_improved.eval()
all_test_imgs, all_test_masks, all_test_paths = [], [], []

with torch.no_grad():
    for imgs, masks in test_loader:
        preds = model_improved(imgs.to(device))
        for i in range(imgs.shape[0]):
            d, _, _, _ = compute_all_metrics(
                (torch.sigmoid(preds[i]).squeeze().cpu().numpy() > 0.5).astype(np.float32),
                masks[i].squeeze().numpy()
            )
            all_test_imgs.append(imgs[i])
            all_test_masks.append(masks[i])
            all_test_paths.append(d)

# Lowest 6 dice scores = hardest cases
hard_indices = sorted(range(len(all_test_paths)), key=lambda x: all_test_paths[x])[:6]

fig, axes = plt.subplots(6, 4, figsize=(18, 26))
fig.suptitle('WEEK 3 – Task 5: Difficult Cases (Thin Vessels / Low Contrast)',
             fontsize=14, fontweight='bold')
cols = ['Original Image', 'Predicted Mask', 'Post-processed Mask', 'Ground Truth']
for ax, col in zip(axes[0], cols):
    ax.set_title(col, fontsize=11, fontweight='bold')

mean = np.array([0.485, 0.456, 0.406]); std = np.array([0.229, 0.224, 0.225])

model_improved.eval()
with torch.no_grad():
    for row_idx, case_idx in enumerate(hard_indices):
        img_t  = all_test_imgs[case_idx]
        mask_t = all_test_masks[case_idx]

        # Denormalize image for display
        img_np = img_t.permute(1,2,0).numpy() * std + mean
        img_np = np.clip(img_np, 0, 1)

        pred_logit = model_improved(img_t.unsqueeze(0).to(device))[0]
        pred_raw, pred_post = full_postprocess(pred_logit)
        gt = mask_t.squeeze().numpy()

        dice_before = all_test_paths[case_idx]
        d2, _, _, _ = compute_all_metrics(pred_post, gt)

        axes[row_idx,0].imshow(img_np);                          axes[row_idx,0].axis('off')
        axes[row_idx,1].imshow(pred_raw,  cmap='gray');  axes[row_idx,1].set_title(f'Dice={dice_before:.3f}', fontsize=8); axes[row_idx,1].axis('off')
        axes[row_idx,2].imshow(pred_post, cmap='gray');  axes[row_idx,2].set_title(f'Post Dice={d2:.3f}',    fontsize=8); axes[row_idx,2].axis('off')
        axes[row_idx,3].imshow(gt,        cmap='gray');          axes[row_idx,3].axis('off')

plt.tight_layout()
plt.savefig('/content/week3_task5_difficult_cases.png', dpi=100, bbox_inches='tight')
plt.show()

# ── CELL 22: Task 6 - Final Results Table ────────────────────
final_results = pd.DataFrame([
    baseline_results,
    improved_results,
    {**post_row, 'Model': 'Improved + Post-processing'}
])
final_results = final_results.rename(columns={'Stage':'Model'})
if 'Stage' in final_results.columns:
    final_results = final_results.drop(columns=['Stage'])

print("\n📊 WEEK 3 – Task 6: FINAL TEST SET RESULTS")
print("=" * 60)
print(final_results.to_string(index=False))

fig, ax = plt.subplots(figsize=(12, 4))
ax.axis('off')
display_df = pd.DataFrame([
    {'Model': 'Baseline U-Net (BCE only)',         **{k:baseline_results[k] for k in ['Dice','IoU','Precision','Recall']}},
    {'Model': 'Improved U-Net (BCE+Dice+Aug+LR)',  **{k:improved_results[k] for k in ['Dice','IoU','Precision','Recall']}},
    {'Model': 'Improved + Post-processing',        'Dice':post_row['Dice'],'IoU':post_row['IoU'],
                                                   'Precision':post_row['Precision'],'Recall':post_row['Recall']},
])
tbl = ax.table(cellText=display_df.values, colLabels=display_df.columns,
               cellLoc='center', loc='center',
               colColours=['#e67e22']*len(display_df.columns))
tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 2.2)
plt.title('WEEK 3 – Task 6: Final Results — All Models Comparison', fontsize=13, fontweight='bold', pad=25)
plt.tight_layout()
plt.savefig('/content/week3_task6_final_results.png', dpi=100, bbox_inches='tight')
plt.show()

# ── CELL 23: Task 6 - Discussion & Failure Summary ───────────
discussion = """
============================================================
WEEK 3 – Task 6: Discussion & Failure Mode Summary
============================================================

WHERE THE MODEL PERFORMS WELL:
  ✅ Large, high-contrast vessels (arteries & veins)
  ✅ Central retinal area with clear illumination
  ✅ Normal fundus images without pathological changes
  ✅ High-quality images (quality score > 0.7)

COMMON FAILURE MODES:
  ❌ Thin capillaries: Sub-pixel vessels missed despite 512×512 input
  ❌ Lesion confusion: Bright lesions (DR exudates) misclassified as vessels
  ❌ Low illumination: Periphery of image where vessels are dim
  ❌ Low-quality images: Blurry or over-exposed fundus scans
  ❌ Optic disc boundary: Ambiguous vessel-like structures around disc

IMPROVEMENTS THAT HELPED:
  → BCE + Dice loss: Addressed class imbalance (~95% background)
  → Augmentation: Improved generalisation across disease types
  → Cosine LR decay: Stable convergence without oscillation
  → Post-processing: Removed false positive noise pixels

SUGGESTIONS FOR FURTHER IMPROVEMENT:
  → Attention U-Net or TransUNet for thin vessel sensitivity
  → Deep supervision (auxiliary losses at each decoder level)
  → Test-time augmentation (TTA) for more robust predictions
  → Separate models per disease category (stratified training)
============================================================
"""
print(discussion)
