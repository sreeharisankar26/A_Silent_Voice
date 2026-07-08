"""
predict.py  —  shared inference helper (used by api.py and webcam_demo.py)

WHAT
    One place that loads the backbone + trained classifier and turns a PIL image
    into {letter, confidence}. Loading happens ONCE when the Predictor is created,
    not per image.

THE "UNCERTAIN" RULE
    If the top confidence is below a threshold, we return "uncertain" instead of a
    confident-but-wrong letter. An honest model is allowed to say "I don't know."
"""

from __future__ import annotations


class Predictor:
    def __init__(self, model_path="models/classifier.joblib",
                 backbone="dinov3", uncertain_threshold=0.5):
        import joblib
        from backbone import get_backbone

        bundle = joblib.load(model_path)
        self.clf = bundle["model"]
        self.backbone = get_backbone(backbone)
        self.threshold = uncertain_threshold

    def predict(self, pil_image):
        feats = self.backbone.extract([pil_image.convert("RGB")])   # (1, dim)
        proba = self.clf.predict_proba(feats)[0]
        idx = int(proba.argmax())
        conf = float(proba[idx])
        letter = str(self.clf.classes_[idx])
        return {
            "letter": letter if conf >= self.threshold else "uncertain",
            "raw_letter": letter,          # the best guess even when uncertain
            "confidence": round(conf, 4),
        }
