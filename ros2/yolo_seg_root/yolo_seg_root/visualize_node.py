#!/usr/bin/env python3
"""
visualize_node.py  —  ROS2 Visualization Node

Subscribes to:
  /camera/image_raw     (sensor_msgs/Image)          ← original image
  /yolo/detections      (yolo_seg_root_msgs/DetectionArray)

Publishes to:
  /yolo/image_annotated (sensor_msgs/Image)  ← for RViz or other viewers

Also shows a local cv2 window if the `display` parameter is True.

Parameters:
  display    : Show local OpenCV window (default: False for headless Jetson)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
import cv2
import numpy as np

from yolo_seg_root_msgs.msg import DetectionArray

CLASS_COLORS = {
    0: (0,  220,  0),    # Green       — CropSmall
    1: (0,  160,  0),    # Dark Green  — CropLarge
    2: (0,    0, 240),   # Red         — WeedSmall
    3: (0,    0, 180),   # Dark Red    — WeedLarge
}
ROOT_COLOR = (255, 0, 255)  # Magenta
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _draw(img: np.ndarray, det_array: DetectionArray) -> np.ndarray:
    """Draw all detections onto the image."""
    for det in det_array.detections:
        color  = CLASS_COLORS.get(det.class_id, (200, 200, 200))
        label  = f"{det.class_name}  {det.confidence:.0%}"
        x1, y1, x2, y2 = det.box_x1, det.box_y1, det.box_x2, det.box_y2

        # Box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Label
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 5), FONT, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)

        # Mask fill (proxy — semi-transparent bbox fill)
        overlay = img.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        img = cv2.addWeighted(img, 1.0, overlay, 0.18, 0)

        # Root point
        if det.has_root:
            rx, ry = int(det.root_x), int(det.root_y)
            cv2.circle(img, (rx, ry), 7, ROOT_COLOR, -1)
            cv2.circle(img, (rx, ry), 9, (255, 255, 255), 1)
            cv2.putText(img, "ROOT", (rx + 10, ry + 4), FONT, 0.40,
                        ROOT_COLOR, 1, cv2.LINE_AA)

    # HUD
    hud = (f"Dets: {det_array.n_detections}  "
           f"Latency: {det_array.inference_ms:.1f} ms  "
           f"FPS: {1000/max(det_array.inference_ms, 1):.1f}")
    cv2.putText(img, hud, (10, 28), FONT, 0.60, (0, 255, 255), 1, cv2.LINE_AA)
    return img


class VisualizeNode(Node):
    def __init__(self):
        super().__init__("visualize_node")

        self.declare_parameter("display", False)
        self.display = self.get_parameter("display").value
        self.bridge  = CvBridge()

        qos_be = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST, depth=2)
        qos_rel = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST, depth=10)

        # Time-synchronized subscribers
        self.img_sub = Subscriber(self, Image,          "/camera/image_raw",  qos_profile=qos_be)
        self.det_sub = Subscriber(self, DetectionArray, "/yolo/detections",   qos_profile=qos_rel)

        self.sync = ApproximateTimeSynchronizer(
            [self.img_sub, self.det_sub], queue_size=5, slop=0.1)
        self.sync.registerCallback(self._callback)

        self.pub = self.create_publisher(
            Image, "/yolo/image_annotated", qos_be)

        if self.display:
            cv2.namedWindow("YOLO-Seg-Root", cv2.WINDOW_NORMAL)

        self.get_logger().info(
            f"Visualize node ready  display={self.display}  "
            "→ /yolo/image_annotated"
        )

    def _callback(self, img_msg: Image, det_msg: DetectionArray):
        frame = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding="bgr8")
        annotated = _draw(frame.copy(), det_msg)

        out_msg = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
        out_msg.header = img_msg.header
        self.pub.publish(out_msg)

        if self.display:
            cv2.imshow("YOLO-Seg-Root", annotated)
            cv2.waitKey(1)

    def destroy_node(self):
        if self.display:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VisualizeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
