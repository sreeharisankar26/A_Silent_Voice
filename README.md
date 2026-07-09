# SignSpeak — Real-Time Sign Language Recognizer

Point a webcam at an American Sign Language (ASL) hand sign and get the predicted
letter — with a visual explanation of what the model looked at, served through an API.

> **Status:** Core pipeline complete. Honest evaluation done on self-captured
> webcam images; results below.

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
**different source** — my own webcam captures (different hand, room, lighting).
The honest number is the project's headline, reported with **precision, recall,
and a confusion matrix**. On my webcam set it drops from a leaky **99.5%** to an
honest **~50%** — and understanding *why* is the whole point (see Results).

This is the same lesson as my [ClinicalAI](#) project, where 76% accuracy hid a
0.59 recall — now applied to images.

## Pipeline

```
Hand image ─▶ MediaPipe hand-crop ─▶ DINOv3 (frozen) ─▶ feature vector ─▶ classifier ─▶ letter
                                                                              │
                                                                              └─▶ attention map

Webcam ─▶ OpenCV ─▶ MediaPipe crop ─▶ FastAPI /predict ─▶ letter + confidence
```

DINOv3 stays frozen; only the small classifier head is trained. MediaPipe crops
each frame to the hand so training and webcam inputs are framed consistently.

## Tech stack

Python · PyTorch · Hugging Face `transformers` · DINOv3 (ViT-S) · scikit-learn ·
OpenCV · FastAPI + Uvicorn · Matplotlib

## Repository layout

```
backbone.py           # frozen feature extractor: DINOv3, MobileNet fallback (shared)
hand_crop.py          # MediaPipe hand detection + crop (version-robust)
extract_features.py   # crop + run images through the backbone, cache features
train_classifier.py   # train the classifier head; standard split (the leaky number)
evaluate_honest.py    # leakage-proof eval on a DIFFERENT source  ← the headline
capture_webcam.py     # snap your own hand signs for the honest test set
diagnose.py           # per-letter confusion breakdown of webcam predictions
explain.py            # attention-map / saliency visualizations
predict.py            # shared inference helper (crops + predicts; used by api + demo)
api.py                # FastAPI /predict endpoint
webcam_demo.py        # live OpenCV demo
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

Backbone: DINOv3 ViT-S (frozen) → StandardScaler + LogisticRegression head.
Honest test set: my own webcam captures — different hand, camera, room, and
lighting — hand-cropped with MediaPipe. 7 letters × 10 images.

| Evaluation | Accuracy | Notes |
|---|---|---|
| Standard random split | **99.5%** | **Leaky** — near-duplicate frames land in both train & test |
| Honest (my webcam, different source) | **50%** | The number that actually matters |

That ~50-point gap is the result: the leaky score measures memorization of one
person's setup; the honest score measures real generalization.

**Per-letter honest accuracy (recall):**

| Letter | Acc | Most-confused-with |
|---|---|---|
| O | 100% | — |
| C | 90% | V |
| B | 80% | I |
| W | 50% | K |
| A | 20% | E, S, M |
| L | 10% | V |
| U | 0% | E, C |

![Honest confusion matrix](assets/confusion_matrix.png)

**Reading the confusion matrix:** the errors are *principled*, not random. Visually-distinct static shapes (O, C, B) generalize
cleanly to a new source at 80–100%. The failures cluster on letters that hinge on
fine finger detail a single still frame can't capture — the closed-fist family
(A/S/T/M/N) and subtle finger configurations (L↔V, U↔E). This mirrors the known
difficulty of static-image fingerspelling, where real systems add motion or depth.

## Experiments — what didn't move the honest number (and why)

Honest evaluation means honestly reporting what failed:

- **Horizontal-flip / mirroring check** — no effect; the webcam wasn't mirrored.
- **Data augmentation** (rotate/shift/scale/jitter on training) — *lowered* honest
  accuracy. My test captures were pose-matched to the canonical training pose, so
  augmenting the training distribution moved it *away* from the test.
- **Adding a synthetic ASL dataset** for diversity — also *lowered* it, due to the
  sim-to-real gap; the base real dataset already fit my (clean) captures better.
- **MediaPipe hand-cropping** — the one change that *helped*: cropping both train
  and test to the hand removed background/face and raised distinct-letter accuracy.

The takeaway: with a clean, pose-matched test set, the bottleneck isn't training
data volume or classifier capacity (99.5% in-domain proves the features separate
the classes) — it's the intrinsic ambiguity of static fingerspelling.

## What I learned (interview talking points)

- **Self-supervised learning / DINOv3** — learned from ~1.7B unlabeled images, so
  its features are general-purpose.
- **Frozen feature extractor / transfer learning** — reuse a big model's features,
  train only a small head; avoids overfitting a small dataset and heavy GPU cost.
- **Data leakage** — why the public 99% is fake, and how I measured the honest number.
- **Domain shift** — a model trained on one person/camera/room degrades on a new
  one; I fixed input framing (MediaPipe cropping) and tested augmentation and
  synthetic data as remedies (and reported honestly that they didn't help here).
- **Attention maps vs Grad-CAM** — visualizing what a vision model focuses on
  (attention for ViTs, Grad-CAM for CNNs).
- **Evaluation** — precision, recall, confusion matrix, and why accuracy alone misleads.
