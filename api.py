"""
api.py  —  STEP 3: serve the model (Week 3)

WHAT
    A FastAPI app with a /predict endpoint. POST an image, get back the predicted
    letter + confidence. The model loads once at startup (see predict.Predictor).

RUN
    uvicorn api:app --reload
    # then, from another terminal:
    curl -F "file=@some_hand.jpg" http://127.0.0.1:8000/predict

    Or open http://127.0.0.1:8000/docs for an interactive upload form.

CONFIG (env vars, optional)
    SIGNSPEAK_BACKBONE   dinov3 | mobilenet   (default dinov3)
    SIGNSPEAK_MODEL      path to classifier.joblib
    SIGNSPEAK_THRESHOLD  uncertain cutoff (default 0.5)
"""

from __future__ import annotations
import io
import os
from fastapi import FastAPI, File, UploadFile
from PIL import Image

from predict import Predictor

app = FastAPI(title="SignSpeak", description="Real-time ASL alphabet recognizer")

# Loaded lazily on first request so `uvicorn api:app` starts instantly and
# `import api` doesn't require torch just to read the module.
_predictor: Predictor | None = None


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor(
            model_path=os.environ.get("SIGNSPEAK_MODEL", "models/classifier.joblib"),
            backbone=os.environ.get("SIGNSPEAK_BACKBONE", "dinov3"),
            uncertain_threshold=float(os.environ.get("SIGNSPEAK_THRESHOLD", "0.5")),
        )
    return _predictor


@app.get("/")
def health():
    return {"status": "ok", "service": "SignSpeak"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    return get_predictor().predict(image)
