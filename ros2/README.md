# YOLO-Seg-Root — ROS2 Deployment on Jetson

A complete ROS2 package for deploying the YOLO-Seg-Root model on a robot with Jetson.

---

## ROS2 Topic Graph

```
/camera/image_raw     /camera/image_processed     /yolo/detections       /yolo/image_annotated
       │                        │                         │                        │
  CameraNode  ──────►  ProcessingNode  ──────►  YOLONode  ──┬───────►  VisualizeNode
                                                             │
                                               (DetectionArray published
                                                to robot controller too)
```

## Package Structure

```
ros2/
├── yolo_seg_root_msgs/              ← Custom message definitions (C++ build)
│   ├── package.xml
│   ├── CMakeLists.txt
│   └── msg/
│       ├── Detection.msg            ← class, box, root_point, confidence
│       └── DetectionArray.msg       ← header, list of Detection, inference_ms
│
└── yolo_seg_root/                   ← Python ROS2 nodes
    ├── package.xml
    ├── setup.py / setup.cfg
    ├── resource/
    ├── launch/
    │   └── pipeline.launch.py       ← Start entire pipeline
    └── yolo_seg_root/
        ├── camera_node.py
        ├── processing_node.py
        ├── yolo_node.py
        └── visualize_node.py
```

---

## Installation on Jetson (ROS2 Humble / Iron)

### 1. Install ROS2 dependencies
```bash
sudo apt install ros-humble-cv-bridge ros-humble-image-transport \
                 ros-humble-message-filters python3-colcon-common-extensions
pip install ultralytics opencv-python onnxruntime-gpu
```

### 2. Export model on training machine
```bash
cd deployment/
python export_model.py --weights ../output/.../best.pt --output ./exported
```

### 3. Copy packages to Jetson
```bash
scp -r deployment/ros2/ jetson@<IP>:~/ros2_ws/src/
scp deployment/exported/yolo_seg_root.onnx jetson@<IP>:~/models/
```

### 4. Build the workspace on Jetson
```bash
cd ~/ros2_ws
colcon build --packages-select yolo_seg_root_msgs yolo_seg_root
source install/setup.bash
```

### 5. (Jetson) Convert ONNX → TensorRT
```bash
trtexec \
  --onnx=~/models/yolo_seg_root.onnx \
  --saveEngine=~/models/yolo_seg_root_fp16.engine \
  --fp16 --workspace=1024
```

---

## Running the Pipeline

### PyTorch (development / testing)
```bash
ros2 launch yolo_seg_root pipeline.launch.py \
  backend:=pytorch \
  model_path:=/home/jetson/models/best.pt \
  source:=0
```

### ONNX (no TensorRT needed)
```bash
ros2 launch yolo_seg_root pipeline.launch.py \
  backend:=onnx \
  model_path:=/home/jetson/models/yolo_seg_root.onnx \
  source:=0
```

### TensorRT FP16 (production — fastest)
```bash
ros2 launch yolo_seg_root pipeline.launch.py \
  backend:=tensorrt \
  model_path:=/home/jetson/models/yolo_seg_root_fp16.engine \
  source:=csi \
  display:=False
```

### Visualize in RViz2
```bash
# In another terminal
rviz2 &
# Add → Image, topic = /yolo/image_annotated
```

---

## Subscribing to Detections (Robot Controller)

Your robot's controller node can read root points directly:

```python
from yolo_seg_root_msgs.msg import DetectionArray

class RobotController(Node):
    def __init__(self):
        super().__init__("robot_controller")
        self.create_subscription(
            DetectionArray, "/yolo/detections", self._on_detections, 10)

    def _on_detections(self, msg: DetectionArray):
        for det in msg.detections:
            if det.has_root:
                self.get_logger().info(
                    f"{det.class_name}: root=({det.root_x:.1f}, {det.root_y:.1f})"
                )
                # → Send to robot arm / weeder actuator
```

---

## Launch Parameters Reference

| Parameter       | Default    | Description                              |
|:----------------|:-----------|:-----------------------------------------|
| `source`        | `0`        | Camera: int index, `"csi"`, or video path |
| `backend`       | `pytorch`  | `pytorch` / `onnx` / `tensorrt`          |
| `model_path`    | `""`       | Path to `.pt` / `.onnx` / `.engine`      |
| `device`        | `cuda`     | `cuda` or `cpu`                          |
| `img_size`      | `640`      | YOLO input resolution                    |
| `conf_threshold`| `0.25`     | Minimum detection confidence             |
| `iou_threshold` | `0.45`     | NMS IoU threshold                        |
| `fps`           | `30`       | Camera capture FPS                       |
| `display`       | `False`    | Show OpenCV window (needs display server)|
