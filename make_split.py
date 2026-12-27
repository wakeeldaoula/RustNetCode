#!/usr/bin/env python3
"""Write splits.csv, using the same file order and seed as the RustNet notebook."""
import csv, glob, os, random, sys
EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")

def stems(split):
    files = sorted(f for f in glob.glob(os.path.join(sys.argv[1], split, "images", "*")) if f.lower().endswith(EXT))
    return [os.path.splitext(os.path.basename(f))[0] for f in files]

train, test = stems("train"), stems("test")
assert len(train) == 90 and len(test) == 10, f"expected 90/10 images, found {len(train)}/{len(test)}"
order = list(range(len(train))); random.Random(0).shuffle(order)
val = set(order[:20])
with open("splits.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["image", "subset"])
    w.writerows([n, "validation" if i in val else "train"] for i, n in enumerate(train))
    w.writerows([n, "test"] for n in test)
print("splits.csv written")
