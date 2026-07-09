"""
train_classifier.py  —  STEP 2: train the small head (Week 2)

WHAT
    Trains a lightweight classifier on cached backbone features, using the
    STANDARD random split. Reports the (leaky, inflated) accuracy and saves it.

    You can train on a UNION of feature splits with --splits, e.g. combine a
    real dataset with a synthetic/second one to add diversity:
        python train_classifier.py --splits train synth

WHY LOGISTIC REGRESSION
    The backbone already turned images into meaningful features, so a simple
    linear classifier separates the 29 letters well. Simple = fast, hard to
    overfit, easy to defend. We wrap it in a StandardScaler via an sklearn Pipeline.

THE LEAKAGE WARNING
    The accuracy printed here will look great (~99%) BECAUSE the ASL dataset is
    video frames of one person: a random split leaks near-duplicate frames into
    both train and test. This is NOT the headline. Run evaluate_honest.py.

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
    ap.add_argument("--splits", nargs="+", default=["train"],
                    help="one or more feature splits to COMBINE for training (e.g. train synth)")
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

    # Load + concatenate every requested split.
    Xs, ys = [], []
    for s in args.splits:
        xp = os.path.join(args.features_dir, f"{s}_X.npy")
        yp = os.path.join(args.features_dir, f"{s}_y.npy")
        Xi, yi = np.load(xp), np.load(yp)
        Xs.append(Xi)
        ys.append(yi)
        print(f"  + {s}: {Xi.shape[0]} samples, {len(set(yi.tolist()))} classes")
    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    print(f"Combined: {X.shape[0]} samples, {X.shape[1]} features, {len(set(y.tolist()))} classes.")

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
    print("    frames leak across the split. It is NOT our headline.")
    print("    Run evaluate_honest.py for the number that actually matters.")
    print("=" * 64 + "\n")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump({"model": clf, "classes": sorted(set(y.tolist()))}, args.out)
    print(f"Saved classifier -> {args.out}")


if __name__ == "__main__":
    main()
