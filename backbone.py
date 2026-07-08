"""
backbone.py  —  the frozen feature extractor (shared by every other script)

BIG PICTURE
    A "backbone" is a large, pretrained vision model that turns an image into a
    fixed-length list of numbers (a "feature vector") describing what's in it.
    We keep it FROZEN — we never train it — and only train a tiny classifier on
    top of its features. That's transfer learning, and it's why this project needs
    almost no data or GPU.

WHY AN ABSTRACTION LAYER (this file)
    We support two interchangeable backbones behind ONE interface:
      - "dinov3"    : Meta's DINOv3 ViT-S. Modern, self-supervised, strong features.
                      BUT it is GATED on Hugging Face (accept license + log in).
      - "mobilenet" : torchvision MobileNetV2. No login, small, always works.
    Every downstream script just calls get_backbone(...).extract(images) and does
    not care which one is running. If DINOv3 can't load, we auto-fall back to
    MobileNet so your pipeline never hard-stops.

INTERFACE each backbone provides:
    .name        -> "dinov3" | "mobilenet"
    .dim         -> length of each feature vector (int)
    .extract(pil_images) -> np.ndarray of shape (len(images), dim)
"""

from __future__ import annotations
import warnings
import numpy as np


# DINOv3 ViT-S model card:
#   https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m
# 224x224 input -> pooler_output is a 384-dim vector summarizing the image.
DINOV3_MODEL_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"


class DinoV3Backbone:
    """Frozen DINOv3 ViT-S feature extractor (via Hugging Face transformers)."""

    name = "dinov3"

    def __init__(self, device: str | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # The processor does the EXACT preprocessing DINOv3 expects (resize to a
        # multiple of the patch size, normalize with the right mean/std). Never
        # hand-roll this — always use the model's own processor.
        self.processor = AutoImageProcessor.from_pretrained(DINOV3_MODEL_ID)
        self.model = AutoModel.from_pretrained(DINOV3_MODEL_ID).to(self.device).eval()
        self.dim = self.model.config.hidden_size  # 384 for ViT-S

    def extract(self, images: list) -> np.ndarray:
        """images: list of PIL.Image -> (N, dim) float32 features."""
        torch = self._torch
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with torch.inference_mode():                 # no gradients -> faster, less memory
            out = self.model(**inputs)
        # pooler_output is the model's single summary vector per image.
        feats = out.pooler_output
        return feats.detach().cpu().numpy().astype("float32")


class MobileNetBackbone:
    """Frozen MobileNetV2 (torchvision) feature extractor. No login required."""

    name = "mobilenet"

    def __init__(self, device: str | None = None):
        import torch
        from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        weights = MobileNet_V2_Weights.IMAGENET1K_V1
        # weights.transforms() is MobileNet's own preprocessing (resize/crop/normalize).
        self.preprocess = weights.transforms()

        model = mobilenet_v2(weights=weights)
        # Replace the 1000-class ImageNet head with a pass-through, so the model
        # outputs its 1280-dim FEATURES instead of class scores.
        model.classifier = torch.nn.Identity()
        self.model = model.to(self.device).eval()
        self.dim = 1280

    def extract(self, images: list) -> np.ndarray:
        torch = self._torch
        batch = torch.stack([self.preprocess(img.convert("RGB")) for img in images])
        batch = batch.to(self.device)
        with torch.inference_mode():
            feats = self.model(batch)
        return feats.detach().cpu().numpy().astype("float32")


def get_backbone(name: str = "dinov3", allow_fallback: bool = True, device: str | None = None):
    """
    Load a backbone by name. If 'dinov3' fails (gated model, no HF login, old
    transformers, no internet) and allow_fallback is True, quietly switch to
    MobileNet so the pipeline keeps running.
    """
    name = name.lower()
    if name == "mobilenet":
        return MobileNetBackbone(device=device)

    if name == "dinov3":
        try:
            return DinoV3Backbone(device=device)
        except Exception as e:  # gated / auth / version / network problems
            if not allow_fallback:
                raise
            warnings.warn(
                "Could not load DINOv3 ("
                f"{type(e).__name__}: {e}). Falling back to MobileNetV2.\n"
                "To use DINOv3: accept the license at\n"
                f"  https://huggingface.co/{DINOV3_MODEL_ID}\n"
                "then run  `huggingface-cli login`  with your access token."
            )
            return MobileNetBackbone(device=device)

    raise ValueError(f"Unknown backbone '{name}'. Use 'dinov3' or 'mobilenet'.")


# The 29 classes in the Kaggle ASL Alphabet dataset, in a fixed order.
ASL_CLASSES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "del", "nothing", "space",
]
