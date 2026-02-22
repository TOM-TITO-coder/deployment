#!/usr/bin/env python3
"""
processing_node.py  —  ROS2 Preprocessing Node

Subscribes to:   /camera/image_raw       (sensor_msgs/Image)
Publishes to:    /camera/image_processed  (sensor_msgs/Image)
                  → Letterbox-resized, 640×640 BGR (ready for YOLO)

Parameters:
  img_size : Model input square size (default: 640)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np


def letterbox(img: np.ndarray, new_shape=(640, 640), color=(114, 114, 114)):
    """Aspect-ratio preserving resize with gray padding."""
    h0, w0 = img.shape[:2]
    r = min(new_shape[0] / h0, new_shape[1] / w0)
    new_w, new_h = int(round(w0 * r)), int(round(h0 * r))
    dw = (new_shape[1] - new_w) / 2
    dh = (new_shape[0] - new_h) / 2
    img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                              cv2.BORDER_CONSTANT, value=color)
    return img


class ProcessingNode(Node):
    def __init__(self):
        super().__init__("processing_node")

        self.declare_parameter("img_size", 640)
        self.img_size = self.get_parameter("img_size").value
        self.bridge = CvBridge()

        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=2,
        )

        self.sub = self.create_subscription(
            Image, "/camera/image_raw", self._callback, qos)
        self.pub = self.create_publisher(
            Image, "/camera/image_processed", qos)

        self.get_logger().info(
            f"Processing node ready  img_size={self.img_size}  "
            "/camera/image_raw → /camera/image_processed"
        )

    def _callback(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        resized = letterbox(frame, new_shape=(self.img_size, self.img_size))

        out_msg = self.bridge.cv2_to_imgmsg(resized, encoding="bgr8")
        out_msg.header = msg.header   # preserve timestamp + frame_id
        self.pub.publish(out_msg)


def main(args=None):
    rclpy.init(args=args)
    node = ProcessingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
