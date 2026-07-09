"""
extract_features.py  —  STEP 1 of the pipeline (Week 1)

WHAT
    Walk a folder of labeled hand images (data/<split>/<LETTER>/*.jpg), optionally
    crop each to just the hand, run it through the frozen backbone (DINOv3 or
    MobileNet), and cache the resulting feature vectors + labels as .npy files.

WHY CACHE
    The backbone is the expensive part. Compute features ONCE, save them, and
    every later step reloads the small .npy files instead of re-running the model.

--crop-hand   [recommended for BOTH train and webcam]
    Uses MediaPipe to crop each image down to the detected hand, so the input to
    DINOv3 is hand-only and consistent across datasets and your webcam. If no hand
    is detected in an image, we fall back to the full image (and report how often).

--augment N   [TRAIN split only; usually leave OFF]
    Add N randomly transformed copies per image. Helps only when your test set is
    messy; with a clean pose-matched test set it can hurt. No horizontal flip.

USAGE
    python extract_features.py --data-dir data/asl_alphabet_train/asl_alphabet_train \
        --split-name train --max-per-class 200 --crop-hand
    python extract_features.py --data-dir data/webcam --split-name webcam --crop-hand

OUTPUT
    data/features/<split>_X.npy, <split>_y.npy, <split>_meta.txt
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
            files = rng.sample(files, max_per_class)
        items.extend((f, label) for f in files)
    return items


def _build_augmenter():
    from torchvision import transforms
    return transforms.Compose([
        transforms.RandomAffine(degrees=15, translate=(0.10, 0.10), scale=(0.85, 1.15)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    ])


def extract_split(data_dir, backbone, batch_size=32, max_per_class=None,
                  augment=0, crop=False, log=print):
    """Run every image (optionally hand-cropped + augmented) through the backbone."""
    items = list_images(data_dir, max_per_class=max_per_class)
    if not items:
        raise SystemExit(f"No images found under {data_dir!r}. Expected <LABEL>/ subfolders.")

    crop_fn = None
    if crop:
        from hand_crop import crop_hand
        crop_fn = crop_hand

    augmenter = _build_augmenter() if augment > 0 else None
    total = len(items) * (1 + augment)
    log(f"Found {len(items)} images across {len(set(l for _, l in items))} classes in {data_dir}"
        + (f"  (+{augment} augmented each -> {total})" if augment else "")
        + ("  [hand-crop ON]" if crop else ""))

    feats_chunks, labels = [], []
    batch_imgs, batch_labels = [], []
    n_cropped = n_missed = 0

    def flush():
        if batch_imgs:
            feats_chunks.append(backbone.extract(batch_imgs))
            labels.extend(batch_labels)
            batch_imgs.clear()
            batch_labels.clear()

    done = 0
    for path, label in items:
        base = Image.open(path).convert("RGB")
        if crop_fn is not None:
            cropped = crop_fn(base)
            if cropped is not None:
                base = cropped
                n_cropped += 1
            else:
                n_missed += 1  # no hand found -> keep full image
        variants = [base] + ([augmenter(base) for _ in range(augment)] if augmenter else [])
        for img in variants:
            batch_imgs.append(img)
            batch_labels.append(label)
            if len(batch_imgs) >= batch_size:
                flush()
        done += len(variants)
        log(f"  ...{done}/{total} images done", end="\r")
    flush()
    log("")

    if crop:
        rate = n_cropped / max(1, n_cropped + n_missed)
        log(f"Hand detected in {n_cropped}/{n_cropped + n_missed} images ({rate:.0%}); "
            f"{n_missed} fell back to full frame.")

    X = np.concatenate(feats_chunks, axis=0).astype("float32")
    y = np.array(labels)
    return X, y


def main():
    ap = argparse.ArgumentParser(description="Cache backbone features for an image folder.")
    ap.add_argument("--data-dir", required=True, help="folder of <LABEL>/ image subfolders")
    ap.add_argument("--split-name", required=True, help="output name, e.g. 'train' or 'webcam'")
    ap.add_argument("--backbone", default="dinov3", choices=["dinov3", "mobilenet"])
    ap.add_argument("--out-dir", default="data/features")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="cap images per letter (recommended ~200 for the leaky train set)")
    ap.add_argument("--augment", type=int, default=0,
                    help="extra augmented copies per image (TRAIN split only; usually 0)")
    ap.add_argument("--crop-hand", action="store_true",
                    help="crop each image to the detected hand (recommended)")
    args = ap.parse_args()

    from backbone import get_backbone
    backbone = get_backbone(args.backbone)
    print(f"Backbone in use: {backbone.name}  (feature dim = {backbone.dim})")

    X, y = extract_split(args.data_dir, backbone, batch_size=args.batch_size,
                         max_per_class=args.max_per_class, augment=args.augment,
                         crop=args.crop_hand)

    os.makedirs(args.out_dir, exist_ok=True)
    xp = os.path.join(args.out_dir, f"{args.split_name}_X.npy")
    yp = os.path.join(args.out_dir, f"{args.split_name}_y.npy")
    np.save(xp, X)
    np.save(yp, y)
    with open(os.path.join(args.out_dir, f"{args.split_name}_meta.txt"), "w") as f:
        f.write(f"backbone={backbone.name}\nfeature_dim={backbone.dim}\n"
                f"num_samples={len(y)}\nnum_classes={len(set(y))}\n"
                f"augment={args.augment}\ncrop_hand={args.crop_hand}\n")

    print(f"Saved features -> {xp}  (shape {X.shape})")
    print(f"Saved labels   -> {yp}")


if __name__ == "__main__":
    main()
