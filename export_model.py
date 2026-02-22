"""
export_model.py  —  Export trained YOLO-Seg-Root model to ONNX and TensorRT.

Run this on your TRAINING machine (Windows/Linux) before copying to Jetson.

Steps:
  1. Loads best.pt + CustomSegmentHead
  2. Traces the compute graph with torch.jit.trace
  3. Exports to ONNX
  4. (Optional) Converts ONNX → TensorRT .engine via trtexec (run on Jetson)

Usage:
    python export_model.py --weights path/to/best.pt --output ./exported
"""

import os
import sys
import argparse
import torch

# ── Self-contained import: use bundled model/ directory ──────────────────
# This works regardless of where the deployment/ folder is placed on disk.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_MODEL_DIR  = os.path.join(_SCRIPT_DIR, "ros2", "yolo_seg_root",
                            "yolo_seg_root", "model")
if _MODEL_DIR not in sys.path:
    sys.path.insert(0, _MODEL_DIR)

from infer_utils import build_custom_model  # noqa: E402

# Portable default — relative to this script
DEFAULT_WEIGHTS = os.path.join(_SCRIPT_DIR, "models", "best.pt")
DEFAULT_OUTPUT  = os.path.join(_SCRIPT_DIR, "exported")
IMG_SIZE        = 640


def export_torchscript(model, output_dir: str) -> str:
    """Trace and export to TorchScript (.torchscript.pt)."""
    print("\n[1/2] Exporting TorchScript...")
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    traced = torch.jit.trace(model.model, dummy, strict=False)
    out_path = os.path.join(output_dir, "yolo_seg_root.torchscript.pt")
    traced.save(out_path)
    print(f"  ✓ TorchScript saved: {out_path}")
    return out_path


def export_onnx(model, output_dir: str) -> str:
    """Export to ONNX with dynamic batch axis."""
    print("\n[2/2] Exporting ONNX...")
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    out_path = os.path.join(output_dir, "yolo_seg_root.onnx")

    torch.onnx.export(
        model.model,
        dummy,
        out_path,
        opset_version      = 13,
        input_names        = ["images"],
        output_names       = ["feats", "pred_masks_raw", "proto", "pred_kpts_raw"],
        dynamic_axes       = {"images": {0: "batch"}},
        do_constant_folding= True,
    )
    print(f"  ✓ ONNX saved: {out_path}")

    # Validate ONNX model
    try:
        import onnx
        onnx.checker.check_model(out_path)
        print("  ✓ ONNX validation passed.")
    except ImportError:
        print("  ⚠ onnx not installed — skipping validation. Run: pip install onnx")
    except Exception as e:
        print(f"  ✗ ONNX validation failed: {e}")

    return out_path


def print_tensorrt_instructions(onnx_path: str):
    """Print the trtexec commands to run on Jetson."""
    print("\n" + "=" * 60)
    print("  TensorRT Conversion (run these commands ON THE JETSON):")
    print("=" * 60)
    print(f"""
  # FP16 (recommended — fast + good accuracy):
  trtexec \\
    --onnx={os.path.basename(onnx_path)} \\
    --saveEngine=yolo_seg_root_fp16.engine \\
    --fp16 \\
    --workspace=1024

  # INT8 (maximum speed, needs calibration):
  trtexec \\
    --onnx={os.path.basename(onnx_path)} \\
    --saveEngine=yolo_seg_root_int8.engine \\
    --int8 \\
    --workspace=1024
""")


def main():
    p = argparse.ArgumentParser(description="Export YOLO-Seg-Root model")
    p.add_argument("--weights", default=DEFAULT_WEIGHTS, help="Path to best.pt")
    p.add_argument("--output",  default=DEFAULT_OUTPUT, help="Output directory")
    p.add_argument("--no-ts",   action="store_true", help="Skip TorchScript export")
    p.add_argument("--no-onnx", action="store_true", help="Skip ONNX export")
    args = p.parse_args()

    os.makedirs(args.output, exist_ok=True)

    print("=" * 60)
    print("  YOLO-Seg-Root Model Export")
    print(f"  Weights : {args.weights}")
    print(f"  Output  : {args.output}")
    print("=" * 60)

    # Load model to CPU for export
    model = build_custom_model(weights_path=args.weights, device="cpu")
    model.model.eval()

    onnx_path = None
    if not args.no_ts:
        export_torchscript(model, args.output)
    if not args.no_onnx:
        onnx_path = export_onnx(model, args.output)

    if onnx_path:
        print_tensorrt_instructions(onnx_path)

    print("\n✓ Export complete!")
    print(f"  Copy files from '{args.output}/' to your Jetson.")


if __name__ == "__main__":
    main()
