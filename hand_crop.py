"""
hand_crop.py  —  detect and crop to just the hand (MediaPipe, version-robust)

WHY
    Webcam frames contain a face, room, and background; the training images are
    almost entirely hand. Cropping every image to the detected hand makes DINOv3's
    input consistent (hand only), so framing barely matters.

WHAT
    crop_hand(pil_image) -> a padded square PIL crop around the hand, or None if
    no hand is found.

VERSION HANDLING
    Older MediaPipe exposes mp.solutions.hands; newer builds removed it in favor
    of the "Tasks" API (HandLandmarker + a downloaded .task model). This module
    tries the legacy API first, then falls back to Tasks (auto-downloading the
    ~7 MB model file once).

REQUIRES
    pip install mediapipe
"""

from __future__ import annotations
import os
import urllib.request
import numpy as np
from PIL import Image

_detect = None  # cached: (rgb_uint8) -> list[(x,y) normalized] or None

_TASK_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
_TASK_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")


def _init_legacy():
    import mediapipe as mp
    hands = mp.solutions.hands.Hands(
        static_image_mode=True, max_num_hands=1, min_detection_confidence=0.3)

    def detect(rgb):
        res = hands.process(rgb)
        if not res.multi_hand_landmarks:
            return None
        return [(p.x, p.y) for p in res.multi_hand_landmarks[0].landmark]

    return detect


def _init_tasks():
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    if not os.path.exists(_TASK_PATH):
        print("Downloading hand_landmarker model (one time)...")
        urllib.request.urlretrieve(_TASK_URL, _TASK_PATH)

    base = python.BaseOptions(model_asset_path=_TASK_PATH)
    opts = vision.HandLandmarkerOptions(
        base_options=base, num_hands=1, min_hand_detection_confidence=0.3)
    detector = vision.HandLandmarker.create_from_options(opts)

    def detect(rgb):
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = detector.detect(mp_img)
        if not res.hand_landmarks:
            return None
        return [(p.x, p.y) for p in res.hand_landmarks[0]]

    return detect


def _get_detect():
    global _detect
    if _detect is None:
        import mediapipe as mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            _detect = _init_legacy()
        else:
            _detect = _init_tasks()
    return _detect


def crop_hand(image: Image.Image, pad: float = 0.12, min_size: int = 40):
    """Return a padded square crop around the hand, or None if none detected."""
    image = image.convert("RGB")
    rgb = np.asarray(image, dtype=np.uint8)
    h, w = rgb.shape[:2]

    pts = _get_detect()(rgb)
    if not pts:
        return None

    xs = [p[0] * w for p in pts]
    ys = [p[1] * h for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)

    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    x0, x1, y0, y1 = x0 - px, x1 + px, y0 - py, y1 + py
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0)
    x0, x1, y0, y1 = cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2

    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(w, int(x1)), min(h, int(y1))
    if x1 - x0 < min_size or y1 - y0 < min_size:
        return None
    return image.crop((x0, y0, x1, y1))
