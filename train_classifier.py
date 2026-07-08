"""
train_classifier.py  —  STEP 2: train the small head (Week 2)

WHAT
    Trains a lightweight classifier on the cached backbone features, using the
    STANDARD random split. Reports the (leaky, inflated) accuracy and saves the
    trained model.

WHY LOGISTIC REGRESSION
    The backbone already turned images into meaningful features, so a simple
    linear classifier separates the 29 letters well. Simple = fast, hard to
    overfit, and easy to defend in an interview. We wrap it in a StandardScaler
    (so every feature is on a comparable scale) using an sklearn Pipeline.

THE LEAKAGE WARNING
    The accuracy printed here will look great (often ~99%) BECAUSE the ASL dataset
    is video frames of one person: a random split leaks near-duplicate frames into
    both train and test. This number is NOT the project's headline. The honest
    number comes from evaluate_honest.py (tested on a different source).

USAGE
    python train_classifier.py            # trains on data/features/train_X.npy

OUTPUT
    models/classifier.joblib   the trained Scaler+LogisticRegression pipeline
"""

from __future__ import annotations
import argparse
import os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", default="data/features")
    ap.add_argument("--split-name", default="train")
    ap.add_argument("--out", default="models/classifier.joblib")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    X = np.load(os.path.join(args.features_dir, f"{args.split_name}_X.npy"))
    y = np.load(os.path.join(args.features_dir, f"{args.split_name}_y.npy"))
    print(f"Loaded {X.shape[0]} samples, {X.shape[1]} features, {len(set(y))} classes.")

    # Standard random split. Stratify keeps class proportions balanced.
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1),
    )
    print("Training logistic-regression head...")
    clf.fit(X_tr, y_tr)

    acc = accuracy_score(y_te, clf.predict(X_te))
    print("\n" + "=" * 64)
    print(f"  Standard random-split accuracy: {acc:.3f}")
    print("  ^ This is the LEAKY number. It looks great because near-duplicate")
    print("    video frames leak across the split. It is NOT our headline.")
    print("    Run evaluate_honest.py for the number that actually matters.")
    print("=" * 64 + "\n")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    # Save the classes alongside the model so downstream code has a fixed order.
    joblib.dump({"model": clf, "classes": sorted(set(y.tolist()))}, args.out)
    print(f"Saved classifier -> {args.out}")


if __name__ == "__main__":
    main()
