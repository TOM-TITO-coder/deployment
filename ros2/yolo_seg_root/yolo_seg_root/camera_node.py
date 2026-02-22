#!/usr/bin/env python3
"""
camera_node.py  —  ROS2 Camera Node

Captures frames from a USB webcam or CSI camera (via GStreamer on Jetson)
and publishes them as sensor_msgs/Image on /camera/image_raw.

Topics published:
  /camera/image_raw    (sensor_msgs/Image)

Parameters (set via YAML or launch file):
  source      : Camera index (int) or "csi" for CSI camera
  width       : Capture width  (default: 1280)
  height      : Capture height (default: 720)
  fps         : Target FPS     (default: 30)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2


def _gst_pipeline(width=1280, height=720, fps=30):
    """GStreamer pipeline string for Jetson CSI camera."""
    return (
        f"nvarguscamerasrc ! "
        f"video/x-raw(memory:NVMM), width={width}, height={height}, "
        f"framerate={fps}/1 ! nvvidconv ! "
        f"video/x-raw, format=BGRx ! videoconvert ! "
        f"video/x-raw, format=BGR ! appsink"
    )


class CameraNode(Node):
    def __init__(self):
        super().__init__("camera_node")

        # --- Parameters ---
        self.declare_parameter("source",  0)
        self.declare_parameter("width",   1280)
        self.declare_parameter("height",  720)
        self.declare_parameter("fps",     30)

        source = self.get_parameter("source").value
        width  = self.get_parameter("width").value
        height = self.get_parameter("height").value
        fps    = self.get_parameter("fps").value

        # --- QoS: best effort, small history for low latency ---
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=2,
        )

        # --- Publisher ---
        self.pub = self.create_publisher(Image, "/camera/image_raw", qos)
        self.bridge = CvBridge()

        # --- Open camera ---
        if str(source) == "csi" or str(source).startswith("nvargus"):
            self.get_logger().info("Opening CSI camera via GStreamer...")
            self.cap = cv2.VideoCapture(_gst_pipeline(width, height, fps),
                                        cv2.CAP_GSTREAMER)
        else:
            src = int(source)
            self.get_logger().info(f"Opening USB camera index={src}")
            self.cap = cv2.VideoCapture(src)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)

        if not self.cap.isOpened():
            self.get_logger().error(f"Cannot open camera source: {source}")
            raise RuntimeError("Camera open failed")

        # --- Timer → publish at target FPS ---
        period = 1.0 / fps
        self.timer = self.create_timer(period, self._capture_and_publish)
        self.get_logger().info(f"Camera node ready @ {fps} FPS → /camera/image_raw")

    def _capture_and_publish(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warn("Camera read failed.")
            return

        msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "camera_frame"
        self.pub.publish(msg)

    def destroy_node(self):
        self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CameraNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
