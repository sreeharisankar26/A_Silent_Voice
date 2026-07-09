"""
test_mirror.py  —  is the webcam saving mirrored images?

Runs every webcam capture through the model TWICE: as-is, and horizontally
flipped. If the flipped version scores much higher, your camera mirrors and we
should flip captures before predicting (a legitimate fix — it removes a
capture artifact, it doesn't tune to the test set).

    python test_mirror.py
"""
import os
import numpy as np
import joblib
from PIL import Image
from backbone import get_backbone

WEBCAM_DIR = "data/webcam"

bundle = joblib.load("models/classifier.joblib")
clf = bundle["model"]
backbone = get_backbone(os.environ.get("SIGNSPEAK_BACKBONE", "dinov3"))

def load_pairs():
    imgs, labels = [], []
    for letter in sorted(os.listdir(WEBCAM_DIR)):
        d = os.path.join(WEBCAM_DIR, letter)
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.lower().endswith((".jpg", ".png")):
                imgs.append(Image.open(os.path.join(d, fn)).convert("RGB"))
                labels.append(letter)
    return imgs, np.array(labels)

imgs, y = load_pairs()

def accuracy(images):
    feats = backbone.extract(images)
    pred = clf.predict(feats)
    return (pred == y).mean(), pred

acc_normal, _ = accuracy(imgs)
acc_flip, _ = accuracy([im.transpose(Image.FLIP_LEFT_RIGHT) for im in imgs])

print(f"\n  as-captured : {acc_normal:.3f}")
print(f"  flipped L-R : {acc_flip:.3f}\n")
if acc_flip > acc_normal + 0.05:
    print(">>> Flipping helps a lot — your webcam mirrors. Flip captures before predicting.")
elif acc_normal > acc_flip + 0.05:
    print(">>> As-captured is better — no mirroring problem. Look elsewhere.")
else:
    print(">>> About the same — mirroring is NOT your main issue.")
