"""
explain.py  —  STEP 3: explainability (Week 3)

WHAT
    Produces a heatmap over a hand image showing where the model "looked."
    - DINOv3 (a Vision Transformer): use the model's ATTENTION weights.
    - MobileNet (a CNN): attention doesn't exist, so we fall back to a
      conv-activation saliency map (an honest, simpler proxy; true Grad-CAM
      is the natural upgrade).

WHY
    Confirms the model focuses on the HAND, not the background wall or lighting.
    A heatmap on the wall would be evidence of the leakage problem. This is the
    image-world sibling of ClinicalAI's SHAP plots.

KEY ViT SUBTLETY (worth knowing for interviews)
    DINOv3's token sequence is [CLS] + [4 register tokens] + [patch tokens].
    To map attention back onto the image we must SKIP the CLS + register tokens
    and keep only the patch tokens, then reshape them into the patch grid.

USAGE
    python explain.py --image path/to/hand.jpg --backbone dinov3
OUTPUT
    <image>_attention.png  (original with heatmap overlaid)
"""

from __future__ import annotations
import argparse
import os
import numpy as np
from PIL import Image


def dinov3_attention_map(image: Image.Image):
    """Return a (Hp, Wp) attention grid over patches for a DINOv3 ViT."""
    import torch
    from transformers import AutoImageProcessor, AutoModel
    from backbone import DINOV3_MODEL_ID

    processor = AutoImageProcessor.from_pretrained(DINOV3_MODEL_ID)
    model = AutoModel.from_pretrained(DINOV3_MODEL_ID, attn_implementation="eager").eval()
    # attn_implementation="eager" is required to get attention weights back.

    inputs = processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        out = model(**inputs, output_attentions=True)

    # Last layer attentions: (batch, heads, tokens, tokens). Average over heads.
    attn = out.attentions[-1][0].mean(0)  # (tokens, tokens)

    num_reg = getattr(model.config, "num_register_tokens", 4)
    prefix = 1 + num_reg                     # CLS + register tokens
    cls_to_patches = attn[0, prefix:]        # how much CLS attends to each patch
    n = cls_to_patches.shape[0]
    grid = int(round(n ** 0.5))              # assumes a square patch grid
    return cls_to_patches[: grid * grid].reshape(grid, grid).cpu().numpy()


def mobilenet_saliency_map(image: Image.Image):
    """Fallback for the CNN backbone: L2 norm of the last conv feature map."""
    import torch
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

    weights = MobileNet_V2_Weights.IMAGENET1K_V1
    model = mobilenet_v2(weights=weights).eval()
    x = weights.transforms()(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        fmap = model.features(x)[0]          # (C, Hp, Wp)
    return fmap.norm(dim=0).cpu().numpy()    # (Hp, Wp) saliency


def overlay_and_save(image: Image.Image, grid: np.ndarray, out_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    heat = grid - grid.min()
    heat = heat / (heat.max() + 1e-8)        # normalize to 0..1

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image)
    # Upscale the coarse patch grid smoothly to the image size.
    ax.imshow(heat, cmap="jet", alpha=0.45,
              extent=(0, image.width, image.height, 0), interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Where the model looked")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved overlay -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--backbone", default="dinov3", choices=["dinov3", "mobilenet"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    image = Image.open(args.image).convert("RGB")
    if args.backbone == "dinov3":
        grid = dinov3_attention_map(image)
    else:
        grid = mobilenet_saliency_map(image)

    out = args.out or os.path.splitext(args.image)[0] + "_attention.png"
    overlay_and_save(image, grid, out)


if __name__ == "__main__":
    main()
