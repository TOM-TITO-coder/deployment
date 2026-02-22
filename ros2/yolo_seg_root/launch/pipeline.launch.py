#!/usr/bin/env python3
"""
pipeline.launch.py  —  ROS2 Launch File

Starts the full YOLO-Seg-Root pipeline:
  CameraNode → ProcessingNode → YOLONode → VisualizeNode

Edit the LaunchConfiguration arguments below to match your Jetson setup.

Usage:
  ros2 launch yolo_seg_root pipeline.launch.py
  ros2 launch yolo_seg_root pipeline.launch.py backend:=tensorrt model_path:=/path/to/model.engine
  ros2 launch yolo_seg_root pipeline.launch.py source:=csi display:=True
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # ── Declare configurable arguments ──────────────────────────────
    args = [
        DeclareLaunchArgument("source",        default_value="0",
                              description="Camera source: int index, 'csi', or video path"),
        DeclareLaunchArgument("width",         default_value="1280",
                              description="Camera capture width"),
        DeclareLaunchArgument("height",        default_value="720",
                              description="Camera capture height"),
        DeclareLaunchArgument("fps",           default_value="30",
                              description="Camera capture FPS"),
        DeclareLaunchArgument("img_size",      default_value="640",
                              description="YOLO input image size"),
        DeclareLaunchArgument("backend",       default_value="pytorch",
                              description="Inference backend: pytorch | onnx | tensorrt"),
        DeclareLaunchArgument("model_path",    default_value="",
                              description="Path to .pt / .onnx / .engine model file"),
        DeclareLaunchArgument("device",        default_value="cuda",
                              description="Inference device: cuda | cpu"),
        DeclareLaunchArgument("conf_threshold",default_value="0.25",
                              description="NMS confidence threshold"),
        DeclareLaunchArgument("iou_threshold", default_value="0.45",
                              description="NMS IoU threshold"),
        DeclareLaunchArgument("display",       default_value="False",
                              description="Show OpenCV window (True/False)"),
    ]

    # ── Nodes ────────────────────────────────────────────────────────
    camera_node = Node(
        package="yolo_seg_root",
        executable="camera_node",
        name="camera_node",
        parameters=[{
            "source": LaunchConfiguration("source"),
            "width":  LaunchConfiguration("width"),
            "height": LaunchConfiguration("height"),
            "fps":    LaunchConfiguration("fps"),
        }],
        output="screen",
    )

    processing_node = Node(
        package="yolo_seg_root",
        executable="processing_node",
        name="processing_node",
        parameters=[{
            "img_size": LaunchConfiguration("img_size"),
        }],
        output="screen",
    )

    yolo_node = Node(
        package="yolo_seg_root",
        executable="yolo_node",
        name="yolo_node",
        parameters=[{
            "backend":        LaunchConfiguration("backend"),
            "model_path":     LaunchConfiguration("model_path"),
            "device":         LaunchConfiguration("device"),
            "img_size":       LaunchConfiguration("img_size"),
            "conf_threshold": LaunchConfiguration("conf_threshold"),
            "iou_threshold":  LaunchConfiguration("iou_threshold"),
        }],
        output="screen",
    )

    visualize_node = Node(
        package="yolo_seg_root",
        executable="visualize_node",
        name="visualize_node",
        parameters=[{
            "display": LaunchConfiguration("display"),
        }],
        output="screen",
    )

    return LaunchDescription(args + [
        camera_node,
        processing_node,
        yolo_node,
        visualize_node,
    ])
