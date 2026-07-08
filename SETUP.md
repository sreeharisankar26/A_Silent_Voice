# SignSpeak — Setup & Run Guide

Everything you need to go from an empty repo to an honest accuracy number and a
live demo. Follow it top to bottom the first time.

---

## 0. Environment

From inside the `ASL-DL` folder:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (PowerShell/CMD)
# source .venv/bin/activate       # macOS/Linux
pip install -r requirements.txt
```

If PyTorch is slow to install or you have an NVIDIA GPU, install the matching
build from https://pytorch.org/get-started/locally/ — otherwise the default CPU
build is fine (just slower on the webcam demo).

---

## 1. Hugging Face login (for the DINOv3 backbone)

DINOv3 is **gated**: you must accept the license AND log in.

1. Accept the license (you've requested this) at
   https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m
   — wait until the page shows access **granted** (usually fast; can take a bit).
2. Create a token at https://huggingface.co/settings/tokens (type: *Read*).
3. Log in from the terminal:

   ```bash
   hf auth login                  # new CLI
   # huggingface-cli login        # older CLI, still works
   ```

   Paste the token when prompted.

**Don't want to wait for approval?** Skip this whole section and add
`--backbone mobilenet` to every command below. The project works identically;
you just swap the feature extractor. (You can even do a full first pass on
MobileNet, then re-run on DINOv3 once approved and compare the honest numbers —
that comparison is itself a great talking point.)

---

## 2. Get the dataset

**Option A — Kaggle CLI (recommended):**

```bash
pip install kaggle
# Put your kaggle.json token in  C:\Users\<you>\.kaggle\kaggle.json
# (Kaggle -> Account -> Create New API Token)
kaggle datasets download -d grassknoted/asl-alphabet -p data --unzip
```

**Option B — manual:** download from
https://www.kaggle.com/datasets/grassknoted/asl-alphabet and unzip into `data/`.

### ⚠️ The nested-folder gotcha

The zip extracts to a **doubly-nested** path:

```
data/asl_alphabet_train/asl_alphabet_train/A/  B/  C/ ... space/
```

`extract_features.py` expects `--data-dir` to point at the folder that *directly*
contains the `A/ B/ C/ ...` subfolders. So use the inner path:

```bash
python extract_features.py ^
  --data-dir data/asl_alphabet_train/asl_alphabet_train ^
  --split-name train --max-per-class 200
```

(`^` is the Windows line-continuation char; on macOS/Linux use `\`. Or just put
it all on one line.)

> **Why `--max-per-class 200`?** The 87k images are ~3000 near-identical frames
> per letter. Capping to 200 randomly-sampled frames keeps feature extraction
> fast and reduces redundancy. It does **not** fix the leakage — only a
> different-source test set does (Step 4).

---

## 3. Train the classifier (and meet the leaky 99%)

```bash
python train_classifier.py
```

You'll see a random-split accuracy near ~99% with a printed warning. That number
is the mirage. Note it, then move on to the number that matters.

---

## 4. The honest evaluation (the headline)

Pick **one** different-source test set:

**Option A — your own webcam (best story):** capture ~10 images per letter,
different hand/room/lighting than the training data.

```bash
python capture_webcam.py --letter A --count 10     # repeat for each letter
python extract_features.py --data-dir data/webcam --split-name webcam
python evaluate_honest.py --split-name webcam
```

**Option B — a second dataset (no webcam needed):** use an independent ASL test
set, e.g. https://www.kaggle.com/datasets/danrasband/asl-alphabet-test . Unzip so
each letter has its own subfolder, then:

```bash
python extract_features.py --data-dir data/asl_alphabet_test --split-name webcam
python evaluate_honest.py --split-name webcam
```

Either way you get: the honest accuracy (expect ~70–85%), a per-letter
precision/recall report, and `models/confusion_matrix.png`. Look for the
off-diagonal hot spots — the letter pairs (like M/N, A/S) the model genuinely
confuses. **That drop from 99% to the honest number, explained, is your resume
headline.**

---

## 5. Explainability, demo, and serving

```bash
# heatmap of where the model looked (confirm it's the HAND, not the wall)
python explain.py --image data/webcam/A/A_000.jpg

# live webcam demo (press q to quit) — record a short GIF for the README
python webcam_demo.py

# serve it: open http://127.0.0.1:8000/docs to upload an image
uvicorn api:app --reload
```

All three accept `--backbone mobilenet` (the API/uvicorn reads the
`SIGNSPEAK_BACKBONE` env var instead). Keep the backbone consistent with whatever
you trained on.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `401 / gated repo` when loading DINOv3 | Not logged in, or license not yet approved | Finish Step 1, or use `--backbone mobilenet` |
| `KeyError: 'dinov3'` / model type unknown | `transformers` too old | `pip install -U "transformers>=4.56"` |
| Falls back to MobileNet with a warning | DINOv3 couldn't load (auth/version/network) | Read the warning; it tells you which; fix or keep MobileNet |
| `No images found under ...` | `--data-dir` points one level too high | Point it at the folder that directly holds `A/ B/ C/...` (the nested path) |
| Webcam demo very slow | Running a big model per frame on CPU | It already predicts every 5th frame; raise `--every`, or use `--backbone mobilenet` |
| `Could not open the webcam` | Wrong camera index / permissions | Try `--camera 1`; grant camera access to your terminal |
| Blank/garbage confusion matrix | Eval set has classes the model never trained on | Make sure webcam letters match trained classes |

---

## Quick reference — full run (DINOv3 path)

```bash
python extract_features.py --data-dir data/asl_alphabet_train/asl_alphabet_train --split-name train --max-per-class 200
python train_classifier.py
python extract_features.py --data-dir data/webcam --split-name webcam
python evaluate_honest.py --split-name webcam
python explain.py --image data/webcam/A/A_000.jpg
python webcam_demo.py
uvicorn api:app --reload
```
