#!/usr/bin/env python3
"""
yolo_node.py  —  ROS2 YOLO Inference Node

Subscribes to:   /camera/image_processed  (sensor_msgs/Image)
Publishes to:    /yolo/detections          (yolo_seg_root_msgs/DetectionArray)
                 /yolo/image_debug         (sensor_msgs/Image)  ← raw + boxes

Supports three inference backends via the `backend` parameter:
  "pytorch"    .pt weights  (CPU/CUDA, easiest)
  "onnx"       .onnx model  (onnxruntime-gpu on Jetson)
  "tensorrt"   .engine      (TensorRT FP16, fastest on Jetson)

Parameters:
  backend        : "pytorch" | "onnx" | "tensorrt"
  model_path     : Path to .pt / .onnx / .engine file
  device         : "cuda" or "cpu"  (pytorch only)
  img_size       : Model input size (default: 640)
  conf_threshold : NMS confidence threshold (default: 0.25)
  iou_threshold  : NMS IoU threshold (default: 0.45)
"""

import time
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from yolo_seg_root_msgs.msg import Detection, DetectionArray

# ---- Constants ----
CLASS_NAMES = {0: "CropSmall", 1: "CropLarge", 2: "WeedSmall", 3: "WeedLarge"}
NM = 32  # mask coefficient channels
NK = 2   # keypoint channels (x, y)


# ====================================================================
#  Backend Loaders
# ====================================================================

def _load_pytorch(model_path: str, device: str):
    """Load .pt checkpoint via PyTorch (requires ultralytics)."""
    import torch
    import os
    import sys

    # Import from bundled model/ directory — self-contained, no workspace deps
    _model_dir = os.path.join(os.path.dirname(__file__), "model")
    if _model_dir not in sys.path:
        sys.path.insert(0, _model_dir)

    from infer_utils import build_custom_model
    from ultralytics.utils.nms import non_max_suppression

    model_wrapper = build_custom_model(weights_path=model_path, device=device)
    model_wrapper.model.eval()

    def infer(tensor_np: np.ndarray):
        t = torch.from_numpy(tensor_np).to(device)
        with torch.no_grad():
            preds, pred_masks_raw, proto, pred_kpts_raw = model_wrapper.model(t)
        # Pack kpts into NMS-passthrough channels
        bs = preds.shape[0]
        kpts_t = pred_kpts_raw  # (bs, 2, anchors) — already correct shape
        preds_with_kpts = torch.cat([preds, kpts_t], dim=1)
        return non_max_suppression(preds_with_kpts,
                                   conf_thres=0.25, iou_thres=0.45,
                                   nc=len(CLASS_NAMES), nm=NM + NK)
    return infer


def _load_onnx(model_path: str, use_cuda: bool):
    """Load .onnx model via onnxruntime."""
    import onnxruntime as ort
    import torch
    from ultralytics.utils.nms import non_max_suppression

    providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                 if use_cuda else ["CPUExecutionProvider"])
    session = ort.InferenceSession(model_path, providers=providers)
    input_name = session.get_inputs()[0].name

    def infer(tensor_np: np.ndarray):
        outputs = session.run(None, {input_name: tensor_np})
        raw = torch.from_numpy(outputs[0].astype(np.float32))
        return non_max_suppression(raw, conf_thres=0.25, iou_thres=0.45,
                                   nc=len(CLASS_NAMES), nm=NM + NK)
    return infer


def _load_tensorrt(model_path: str):
    """Load .engine via TensorRT (Jetson only)."""
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa
    import torch
    from ultralytics.utils.nms import non_max_suppression

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    with open(model_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()

    # Allocate I/O buffers
    inputs, outputs, bindings = [], [], []
    stream = cuda.Stream()
    for binding in engine:
        shape = tuple(engine.get_binding_shape(binding))
        host_mem = cuda.pagelocked_empty(shape, dtype=np.float32)
        dev_mem  = cuda.mem_alloc(host_mem.nbytes)
        bindings.append(int(dev_mem))
        if engine.binding_is_input(binding):
            inputs.append({"host": host_mem, "device": dev_mem})
        else:
            outputs.append({"host": host_mem, "device": dev_mem})

    def infer(tensor_np: np.ndarray):
        np.copyto(inputs[0]["host"], tensor_np.ravel())
        cuda.memcpy_htod_async(inputs[0]["device"], inputs[0]["host"], stream)
        context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
        cuda.memcpy_dtoh_async(outputs[0]["host"], outputs[0]["device"], stream)
        stream.synchronize()
        raw = torch.from_numpy(outputs[0]["host"][np.newaxis].astype(np.float32))
        return non_max_suppression(raw, conf_thres=0.25, iou_thres=0.45,
                                   nc=len(CLASS_NAMES), nm=NM + NK)
    return infer


# ====================================================================
#  Parser: NMS output → ROS2 messages
# ====================================================================

def _to_ros_detections(nms_out, orig_h: int, orig_w: int,
                        img_size: int) -> list:
    """Convert NMS output rows to Detection ROS2 message objects."""
    detections = []
    det = nms_out[0]
    if det is None or len(det) == 0:
        return detections

    sx, sy = orig_w / img_size, orig_h / img_size

    for row in det:
        if hasattr(row, "cpu"):
            row = row.cpu().numpy()
        x1, y1, x2, y2 = row[:4]
        cls_id = int(row[5])

        d = Detection()
        d.class_id   = cls_id
        d.class_name = CLASS_NAMES.get(cls_id, f"cls_{cls_id}")
        d.confidence = float(row[4])
        d.box_x1 = int(x1 * sx);  d.box_y1 = int(y1 * sy)
        d.box_x2 = int(x2 * sx);  d.box_y2 = int(y2 * sy)

        if len(row) >= 6 + NM + NK:
            d.root_x  = float(row[6 + NM]) * sx
            d.root_y  = float(row[6 + NM + 1]) * sy
            d.has_root = True
        else:
            d.has_root = False

        detections.append(d)
    return detections


# ====================================================================
#  ROS2 Node
# ====================================================================

class YOLONode(Node):
    def __init__(self):
        super().__init__("yolo_node")

        # --- Declare parameters ---
        self.declare_parameter("backend",        "pytorch")
        self.declare_parameter("model_path",     "")
        self.declare_parameter("device",         "cuda")
        self.declare_parameter("img_size",       640)
        self.declare_parameter("conf_threshold", 0.25)
        self.declare_parameter("iou_threshold",  0.45)

        backend    = self.get_parameter("backend").value
        model_path = self.get_parameter("model_path").value
        device     = self.get_parameter("device").value
        self.img_size = self.get_parameter("img_size").value

        self.get_logger().info(
            f"Loading YOLO backend='{backend}'  model='{model_path}'  device='{device}'"
        )

        # Load selected backend
        if backend == "pytorch":
            self._infer = _load_pytorch(model_path, device)
        elif backend == "onnx":
            self._infer = _load_onnx(model_path, use_cuda=(device == "cuda"))
        elif backend == "tensorrt":
            self._infer = _load_tensorrt(model_path)
        else:
            raise ValueError(f"Unknown backend: {backend}")

        self.bridge = CvBridge()

        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=2,
        )
        qos_reliable = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Subscribe to processed images
        self.sub = self.create_subscription(
            Image, "/camera/image_processed", self._callback, qos)

        # Publish detection results (reliable — used by robot controller)
        self.pub_det = self.create_publisher(
            DetectionArray, "/yolo/detections", qos_reliable)

        self.get_logger().info(
            "YOLO node ready  /camera/image_processed → /yolo/detections"
        )

    def _callback(self, msg: Image):
        # Decode image
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        orig_h, orig_w = frame.shape[:2]

        # Convert to float32 NCHW tensor
        rgb = frame[:, :, ::-1].transpose(2, 0, 1)
        tensor = np.ascontiguousarray(rgb, dtype=np.float32)[np.newaxis] / 255.0

        t0 = time.monotonic()
        nms_out = self._infer(tensor)
        latency_ms = (time.monotonic() - t0) * 1000.0

        # Build DetectionArray message
        da = DetectionArray()
        da.header          = msg.header   # inherit original timestamp
        da.detections      = _to_ros_detections(nms_out, orig_h, orig_w, self.img_size)
        da.n_detections    = len(da.detections)
        da.inference_ms    = float(latency_ms)

        self.pub_det.publish(da)

        self.get_logger().debug(
            f"frame {msg.header.stamp.sec}: "
            f"{da.n_detections} detections  {latency_ms:.1f} ms"
        )


def main(args=None):
    rclpy.init(args=args)
    node = YOLONode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
