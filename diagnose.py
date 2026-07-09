"""
diagnose.py  —  where do the wrong predictions actually go?

For each true webcam letter, print the top predicted classes (across ALL 29
trained classes). This reveals whether failures are handshape confusions
(e.g. A -> S) or framing noise (predictions scattered everywhere).

    python diagnose.py
"""
import numpy as np
import joblib
from collections import Counter

bundle = joblib.load("models/classifier.joblib")
clf = bundle["model"]

X = np.load("data/features/webcam_X.npy")
y = np.load("data/features/webcam_y.npy")
pred = clf.predict(X)

# Confidence of each prediction, to see if the model is unsure or confidently wrong.
proba = clf.predict_proba(X)
conf = proba.max(axis=1)

print(f"{len(y)} webcam samples | overall accuracy = {(pred == y).mean():.3f}\n")
for letter in sorted(set(y.tolist())):
    mask = y == letter
    counts = Counter(pred[mask].tolist())
    top = ", ".join(f"{p}:{n}" for p, n in counts.most_common(4))
    print(f"True {letter:>4}  (n={mask.sum():2d}, avg conf {conf[mask].mean():.2f})  ->  {top}")
