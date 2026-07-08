# SignSpeak — Real-Time Sign Language Recognizer

Point a webcam at an American Sign Language (ASL) hand sign and get the predicted
letter — with a visual explanation of what the model looked at, served through an API.

> **Status:** 🚧 In progress. This README will be filled with results, screenshots,
> and the honest accuracy number as the project is built.

## The idea in one line

Use a large pretrained vision model (**DINOv3**) as a *frozen feature extractor*,
train a *small* classifier on top, and — most importantly — **measure the honest
generalization accuracy instead of a leaky, inflated one.**

## The headline: leakage-proof evaluation

Popular Kaggle ASL notebooks report **~99% accuracy**. That number is a mirage.
The standard ASL Alphabet dataset is built from video frames of a single person
signing — hundreds of near-identical shots (same hand, same wall, same lighting).
A random train/test split drops near-duplicate frames into *both* sets, so the
model memorizes *"this hand + this wall = A"* instead of learning the sign. It
collapses on a real webcam.

**What SignSpeak does differently:** train on the dataset, but evaluate on a
**different source** — my own webcam captures (different hand, room, lighting) or
a second ASL dataset. The honest number (expected ~70–85%, not 99%) is the
project's headline, reported with **precision, recall, and a confusion matrix**.

This is the same lesson as my [ClinicalAI](#) project, where 76% accuracy hid a
0.59 recall — now applied to images.

## Pipeline

```
Hand image ─▶ DINOv3 (frozen) ─▶ feature vector ─▶ lightweight classifier ─▶ letter
                                                        │
                                                        └─▶ attention map ("what it looked at")

Webcam ─▶ OpenCV ─▶ FastAPI /predict ─▶ letter + confidence + attention overlay
```

DINOv3 stays frozen; only the small classifier head is trained.

## Tech stack

Python · PyTorch · Hugging Face `transformers` · DINOv3 (ViT-S) · scikit-learn ·
OpenCV · FastAPI + Uvicorn · Matplotlib

## Repository layout

```
backbone.py           # frozen feature extractor: DINOv3, MobileNet fallback (shared)
extract_features.py   # run images through the backbone, cache feature vectors (Week 1)
train_classifier.py   # train the classifier head; standard split         (Week 2)
evaluate_honest.py    # leakage-proof eval on a DIFFERENT source           (Week 2)  ← the headline
capture_webcam.py     # snap your own hand signs for the honest test set   (Week 2)
explain.py            # attention-map / saliency visualizations            (Week 3)
predict.py            # shared inference helper (used by api + demo)       (Week 3)
api.py                # FastAPI /predict endpoint                          (Week 3)
webcam_demo.py        # live OpenCV demo                                   (Week 3)
requirements.txt
data/
  train/              # ASL Alphabet dataset (Kaggle) — gitignored
  webcam/             # my own captures for honest eval — gitignored
  features/           # cached DINOv3 feature vectors (.npy) — gitignored
models/               # trained classifier — gitignored
```

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

## Results

_To be filled in after Week 2._

| Evaluation | Accuracy | Notes |
|---|---|---|
| Standard random split | ~99% (expected) | **Leaky** — near-duplicate frames in train & test |
| Honest (different source) | _TBD_ | The number that actually matters |

## What I learned (interview talking points)

- **Self-supervised learning / DINOv3** — learned from ~1.7B unlabeled images, so
  its features are general-purpose.
- **Frozen feature extractor / transfer learning** — reuse a big model's features,
  train only a small head; avoids overfitting a small dataset and heavy GPU cost.
- **Data leakage** — why the public 99% is fake, and how I measured the honest number.
- **Attention maps vs Grad-CAM** — visualizing what a vision model focuses on
  (attention for ViTs, Grad-CAM for CNNs).
- **Evaluation** — precision, recall, confusion matrix, and why accuracy alone misleads.
