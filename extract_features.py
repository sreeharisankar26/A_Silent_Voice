"""
extract_features.py  —  STEP 1 of the pipeline (Week 1)

WHAT
    Walk a folder of labeled hand images (data/<split>/<LETTER>/*.jpg), run each
    image through the frozen backbone (DINOv3 or MobileNet), and cache the
    resulting feature vectors + labels to disk as .npy files.

WHY CACHE
    The backbone is the expensive part. Compute features ONCE, save them, and
    every later step (training, honest eval) reloads the small .npy files instead
    of re-running the heavy model. This is the single biggest speed win.

USAGE
    # training features (cap frames/letter so near-duplicates don't dominate)
    python extract_features.py --data-dir data/train   --split-name train  --max-per-class 200
    # honest-eval features from your own webcam captures
    python extract_features.py --data-dir data/webcam  --split-name webcam

OUTPUT
    data/features/<split>_X.npy   float32, shape (N, feature_dim)
    data/features/<split>_y.npy   string labels, shape (N,)
    data/features/<split>_meta.txt  human-readable summary (backbone, counts)
"""

from __future__ import annotations
import argparse
import os
import random
import numpy as np
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}  # supported image types


def list_images(data_dir: str, max_per_class: int | None = None, seed: int = 0):
    """Return a list of (image_path, label) pairs from data_dir/<LABEL>/<file>."""
    rng = random.Random(seed)
    items: list[tuple[str, str]] = []
    for label in sorted(os.listdir(data_dir)):
        cls_dir = os.path.join(data_dir, label)
        if not os.path.isdir(cls_dir):
            continue
        files = [
            os.path.join(cls_dir, fn)
            for fn in sorted(os.listdir(cls_dir))
            if os.path.splitext(fn)[1].lower() in IMG_EXTS
        ]
        if max_per_class is not None and len(files) > max_per_class:
            # Sample instead of taking the first N, so we don't grab one
            # contiguous run of near-identical video frames.
            files = rng.sample(files, max_per_class)
        items.extend((f, label) for f in files)
    return items


def extract_split(data_dir, backbone, batch_size=32, max_per_class=None, log=print):
    """Run every image through the backbone; return (X, y)."""
    items = list_images(data_dir, max_per_class=max_per_class)
    if not items:
        raise SystemExit(f"No images found under {data_dir!r}. Expected <LABEL>/ subfolders.")

    log(f"Found {len(items)} images across "
        f"{len(set(l for _, l in items))} classes in {data_dir}")

    feats_chunks, labels = [], []
    batch_imgs, batch_labels = [], []

    def flush():
        if batch_imgs:
            feats_chunks.append(backbone.extract(batch_imgs))
            labels.extend(batch_labels)

    for i, (path, label) in enumerate(items, 1):
        batch_imgs.append(Image.open(path).convert("RGB"))
        batch_labels.append(label)
        if len(batch_imgs) == batch_size:
            flush()
            batch_imgs, batch_labels = [], []
            log(f"  ...{i}/{len(items)} images done", end="\r")
    flush()  # leftover partial batch
    log("")  # newline after the \r progress line

    X = np.concatenate(feats_chunks, axis=0).astype("float32")
    y = np.array(labels)
    return X, y


def main():
    ap = argparse.ArgumentParser(description="Cache backbone features for an image folder.")
    ap.add_argument("--data-dir", required=True, help="folder of <LABEL>/ image subfolders")
    ap.add_argument("--split-name", required=True, help="name for output files, e.g. 'train' or 'webcam'")
    ap.add_argument("--backbone", default="dinov3", choices=["dinov3", "mobilenet"])
    ap.add_argument("--out-dir", default="data/features")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="cap images per letter (recommended ~200 for the leaky train set)")
    args = ap.parse_args()

    from backbone import get_backbone  # imported here so --help works without torch installed
    backbone = get_backbone(args.backbone)
    print(f"Backbone in use: {backbone.name}  (feature dim = {backbone.dim})")

    X, y = extract_split(args.data_dir, backbone,
                         batch_size=args.batch_size, max_per_class=args.max_per_class)

    os.makedirs(args.out_dir, exist_ok=True)
    xp = os.path.join(args.out_dir, f"{args.split_name}_X.npy")
    yp = os.path.join(args.out_dir, f"{args.split_name}_y.npy")
    np.save(xp, X)
    np.save(yp, y)
    with open(os.path.join(args.out_dir, f"{args.split_name}_meta.txt"), "w") as f:
        f.write(f"backbone={backbone.name}\nfeature_dim={backbone.dim}\n"
                f"num_samples={len(y)}\nnum_classes={len(set(y))}\n")

    print(f"Saved features -> {xp}  (shape {X.shape})")
    print(f"Saved labels   -> {yp}")


if __name__ == "__main__":
    main()
