# YOLO-Seg-Root — Jetson Deployment

All deployment code uses **ROS2**. The full guide is in [`ros2/README.md`](./ros2/README.md).

---

## Directory Structure

```
deployment/
├── export_model.py          # Export best.pt → ONNX (run on training machine first)
├── requirements.txt         # Python dependencies
├── models/
│   └── README.md            # ← put best.pt here before exporting
└── ros2/
    ├── README.md            # Full ROS2 setup + run guide
    ├── yolo_seg_root_msgs/  # Custom ROS2 messages (C++ build)
    │   ├── package.xml
    │   ├── CMakeLists.txt
    │   └── msg/
    │       ├── Detection.msg
    │       └── DetectionArray.msg
    └── yolo_seg_root/       # ROS2 Python nodes
        ├── package.xml
        ├── setup.py
        ├── setup.cfg
        ├── resource/
        ├── launch/
        │   └── pipeline.launch.py
        └── yolo_seg_root/
            ├── camera_node.py
            ├── processing_node.py
            ├── yolo_node.py
            ├── visualize_node.py
            └── model/           # Bundled model code (self-contained)
                ├── modules.py
                ├── infer_utils.py
                └── yolov11-seg-root.yaml
```

---

## Quick Start

### Step 1 — Export model (on training machine)
```bash
# Place best.pt in deployment/models/ first, then:
cd deployment/
pip install -r requirements.txt
python export_model.py
```

### Step 2 — Transfer to Jetson
```bash
scp -r deployment/ jetson@<IP>:~/yolo_seg_root/
```

### Step 3 — Convert ONNX → TensorRT (on Jetson)
```bash
trtexec \
  --onnx=~/yolo_seg_root/exported/yolo_seg_root.onnx \
  --saveEngine=~/yolo_seg_root/exported/yolo_seg_root_fp16.engine \
  --fp16 --workspace=1024
```

### Step 4 — Build & Run ROS2 (on Jetson)
```bash
cp -r ~/yolo_seg_root/ros2/* ~/ros2_ws/src/
cd ~/ros2_ws
colcon build --packages-select yolo_seg_root_msgs yolo_seg_root
source install/setup.bash

ros2 launch yolo_seg_root pipeline.launch.py \
  backend:=tensorrt \
  model_path:=~/yolo_seg_root/exported/yolo_seg_root_fp16.engine \
  source:=csi
```

> See [`ros2/README.md`](./ros2/README.md) for full parameter reference and RViz2 visualization setup.
