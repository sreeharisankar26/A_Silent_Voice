"""
predict.py  —  shared inference helper (used by api.py and webcam_demo.py)

WHAT
    Loads the backbone + trained classifier once, and turns a PIL image into
    {letter, confidence}. If crop_hand=True, it first crops to the detected hand
    (matching how the model was trained) so the live demo/API see hand-only input.

THE "UNCERTAIN" RULE
    If the top confidence is below a threshold, return "uncertain" instead of a
    confident-but-wrong letter. An honest model may say "I don't know."
"""

from __future__ import annotations


class Predictor:
    def __init__(self, model_path="models/classifier.joblib",
                 backbone="dinov3", uncertain_threshold=0.5, crop_hand=True):
        import joblib
        from backbone import get_backbone

        bundle = joblib.load(model_path)
        self.clf = bundle["model"]
        self.backbone = get_backbone(backbone)
        self.threshold = uncertain_threshold

        self.crop_fn = None
        if crop_hand:
            try:
                from hand_crop import crop_hand as _crop
                self.crop_fn = _crop
            except Exception:
                self.crop_fn = None  # mediapipe missing -> just use full frame

    def predict(self, pil_image):
        img = pil_image.convert("RGB")
        hand_found = True
        if self.crop_fn is not None:
            cropped = self.crop_fn(img)
            if cropped is not None:
                img = cropped
            else:
                hand_found = False

        feats = self.backbone.extract([img])          # (1, dim)
        proba = self.clf.predict_proba(feats)[0]
        idx = int(proba.argmax())
        conf = float(proba[idx])
        letter = str(self.clf.classes_[idx])
        return {
            "letter": letter if conf >= self.threshold else "uncertain",
            "raw_letter": letter,
            "confidence": round(conf, 4),
            "hand_found": hand_found,
        }
