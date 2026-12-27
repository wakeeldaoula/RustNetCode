#!/usr/bin/env python3
"""95% percentile bootstrap intervals over test images, from the saved prediction masks.

  python bootstrap.py --pred runs/.../results/pred_masks --masks NWRD/test/masks
Bounds can differ in the third decimal from the article because of the resampling seed.
"""
import argparse, glob, os
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

a = argparse.ArgumentParser()
a.add_argument("--pred", required=True); a.add_argument("--masks", required=True)
a.add_argument("--n", type=int, default=1000); a.add_argument("--seed", type=int, default=0)
args = a.parse_args()

counts = []
for p in sorted(glob.glob(os.path.join(args.pred, "*.png"))):
    pred = Image.open(p).convert("L")
    gt = Image.open(os.path.join(args.masks, os.path.basename(p))).convert("L").resize(pred.size, Image.NEAREST)
    pred, gt = np.array(pred) > 0, np.array(gt) > 0
    counts.append([(pred & gt).sum(), (pred & ~gt).sum(), (~pred & gt).sum(), (~pred & ~gt).sum()])
counts = np.array(counts, dtype=np.float64)

def metrics(c):
    tp, fp, fn, tn = c
    n = c.sum()
    pr, re, sp = tp / (tp + fp), tp / (tp + fn), tn / (tn + fp)
    mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
    return dict(precision=pr, recall=re, f1=2 * tp / (2 * tp + fp + fn), iou=tp / (tp + fp + fn), accuracy=po,
                specificity=sp, balanced_accuracy=(re + sp) / 2, npv=tn / (tn + fn), mcc=mcc, kappa=(po - pe) / (1 - pe))

rng = np.random.default_rng(args.seed)
boot = [metrics(counts[rng.integers(0, len(counts), len(counts))].sum(0)) for _ in range(args.n)]
for k, v in metrics(counts.sum(0)).items():
    lo, hi = np.percentile([b[k] for b in boot], [2.5, 97.5])
    print(f"{k:18s} {v:.4f}  [{lo:.3f}, {hi:.3f}]")
