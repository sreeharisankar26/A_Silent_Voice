"""
show_crops.py  —  save what the model actually sees after hand-cropping.

Writes 2 cropped samples per webcam letter into crops_preview/ so we can check
whether the crop is capturing the hand cleanly (and not cutting off fingers).
Filenames tagged 'crop' (hand found) or 'FULL' (detector missed -> full frame).

    python show_crops.py
"""
import os
from PIL import Image
from hand_crop import crop_hand

OUT = "crops_preview"
os.makedirs(OUT, exist_ok=True)

for letter in sorted(os.listdir("data/webcam")):
    d = os.path.join("data/webcam", letter)
    if not os.path.isdir(d):
        continue
    files = [f for f in sorted(os.listdir(d)) if f.lower().endswith((".jpg", ".png"))][:2]
    for i, fn in enumerate(files):
        img = Image.open(os.path.join(d, fn)).convert("RGB")
        c = crop_hand(img)
        tag = "crop" if c is not None else "FULL"
        (c or img).save(os.path.join(OUT, f"{letter}_{i}_{tag}.jpg"))

print(f"Saved previews to {OUT}/")
