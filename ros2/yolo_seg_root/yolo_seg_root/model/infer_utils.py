"""
infer_utils.py  —  Minimal inference utilities (deployment-only, self-contained).

Contains only what is needed to load and run the model for inference.
Training utilities (loss, augmentation, etc.) are NOT included here.
"""

import os
import sys
import torch
from types import SimpleNamespace
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG

# ---------------------------------------------------------------------------
# Self-referencing path — always resolves relative to THIS file's location,
# regardless of where the deployment directory is placed on disk.
# ---------------------------------------------------------------------------
_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
_YAML_PATH = os.path.join(_MODEL_DIR, "yolov11-seg-root.yaml")

# Add this directory to sys.path so `from modules import CustomSegmentHead` works
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)

from modules import CustomSegmentHead  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLASS_NAMES = {0: "CropSmall", 1: "CropLarge", 2: "WeedSmall", 3: "WeedLarge"}

CLASS_COLORS = {                # BGR
    0: (0,   220,   0),         # Green       — CropSmall
    1: (0,   160,   0),         # Dark Green  — CropLarge
    2: (0,     0, 240),         # Red         — WeedSmall
    3: (0,     0, 180),         # Dark Red    — WeedLarge
}

ROOT_POINT_COLOR = (255, 0, 255)   # Magenta

_DEFAULT_HYPS = {"box": 7.5, "cls": 0.5, "dfl": 1.5, "pose": 12.0}


# ---------------------------------------------------------------------------
# Model Builder
# ---------------------------------------------------------------------------
def build_custom_model(weights_path: str = None, device: str = "cpu"):
    """
    Build the YOLO-Seg-Root model from the bundled YAML + swap in CustomSegmentHead.

    Steps:
      1. Load architecture from bundled yolov11-seg-root.yaml.
      2. Load pretrained backbone weights (yolo11n-seg.pt — looked up by Ultralytics).
      3. Swap standard Segment head → CustomSegmentHead.
      4. Optionally load fine-tuned weights (.pt).
      5. Patch model.args with required hyperparameters.

    Args:
        weights_path : Path to fine-tuned .pt file (optional).
        device       : "cuda" or "cpu".

    Returns:
        Ultralytics YOLO wrapper with CustomSegmentHead.
    """
    print(f"[infer_utils] Building model from: {_YAML_PATH}")
    model = YOLO(_YAML_PATH)

    try:
        model.load("yolo11n-seg.pt")
        print("[infer_utils] Loaded pretrained backbone (yolo11n-seg.pt)")
    except Exception as e:
        print(f"[infer_utils] Backbone load warning: {e}")

    # Swap head
    old_head = model.model.model[-1]
    ch = tuple(m[0].conv.in_channels for m in old_head.cv2)
    new_head = CustomSegmentHead(
        nc=old_head.nc, nm=old_head.nm, npr=old_head.npr, ch=ch
    )
    for attr in ("cv2", "cv4", "proto", "dfl", "anchors", "stride", "i", "f", "type"):
        setattr(new_head, attr, getattr(old_head, attr))
    model.model.model[-1] = new_head
    print("[infer_utils] Head swapped → CustomSegmentHead")

    # Load fine-tuned weights
    if weights_path and os.path.exists(weights_path):
        model.load(weights_path)
        print(f"[infer_utils] Loaded fine-tuned weights: {weights_path}")
    elif weights_path:
        print(f"[infer_utils] Warning: weights not found at {weights_path}")

    # Patch args
    inner = model.model
    if not hasattr(inner, "args"):
        inner.args = DEFAULT_CFG
    if isinstance(inner.args, dict):
        inner.args = SimpleNamespace(**inner.args)
    for k, v in _DEFAULT_HYPS.items():
        if not hasattr(inner.args, k):
            setattr(inner.args, k, v)

    model.to(device)
    return model
