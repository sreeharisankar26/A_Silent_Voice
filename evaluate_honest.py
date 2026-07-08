"""
evaluate_honest.py  —  THE HEADLINE OF THE PROJECT (Week 2)

WHAT
    Loads the trained classifier and measures it on features from a DIFFERENT
    source than training (your webcam captures, or a second ASL dataset).
    Prints precision/recall per letter and saves a confusion matrix.

WHY THIS IS THE POINT
    The random-split accuracy in train_classifier.py is inflated by leakage.
    Real generalization is measured on data from a different origin. The honest
    number (expected ~70-85%) is the resume headline, because it proves you
    understand data leakage and generalization.

USAGE
    python evaluate_honest.py            # evaluates on data/features/webcam_*.npy

OUTPUT
    printed classification report (precision / recall / F1 per letter)
    models/confusion_matrix.png
"""

from __future__ import annotations
import argparse
import os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", default="data/features")
    ap.add_argument("--split-name", default="webcam", help="the DIFFERENT-source split")
    ap.add_argument("--model", default="models/classifier.joblib")
    ap.add_argument("--fig", default="models/confusion_matrix.png")
    args = ap.parse_args()

    import joblib
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay,
    )
    import matplotlib
    matplotlib.use("Agg")  # save to file without needing a display
    import matplotlib.pyplot as plt

    bundle = joblib.load(args.model)
    clf, classes = bundle["model"], bundle["classes"]

    X = np.load(os.path.join(args.features_dir, f"{args.split_name}_X.npy"))
    y = np.load(os.path.join(args.features_dir, f"{args.split_name}_y.npy"))
    print(f"Evaluating on {len(y)} held-out '{args.split_name}' samples "
          f"(a DIFFERENT source than training).")

    y_pred = clf.predict(X)
    acc = accuracy_score(y, y_pred)

    print("\n" + "=" * 64)
    print(f"  HONEST accuracy (different source): {acc:.3f}")
    print("  ^ THIS is the project's headline number. Lower than the leaky")
    print("    random-split score, and far more meaningful.")
    print("=" * 64 + "\n")

    # Only report on classes actually present in this eval set.
    labels_present = sorted(set(y.tolist()))
    print(classification_report(y, y_pred, labels=labels_present, zero_division=0))

    cm = confusion_matrix(y, y_pred, labels=labels_present)
    fig, ax = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay(cm, display_labels=labels_present).plot(
        ax=ax, cmap="Blues", xticks_rotation="vertical", colorbar=False
    )
    ax.set_title(f"SignSpeak — honest confusion matrix (acc={acc:.2f})")
    os.makedirs(os.path.dirname(args.fig), exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.fig, dpi=150)
    print(f"Saved confusion matrix -> {args.fig}")
    print("Look for off-diagonal hot spots (e.g. M/N, A/S) — those are the "
          "letter pairs the model finds genuinely hard.")


if __name__ == "__main__":
    main()
