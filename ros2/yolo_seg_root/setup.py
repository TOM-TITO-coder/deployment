#!/usr/bin/env python3
from setuptools import setup
from glob import glob
import os

package_name = "yolo_seg_root"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages",
            ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"),
            glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Your Name",
    maintainer_email="your@email.com",
    description="YOLO-Seg-Root ROS2 inference pipeline for Jetson",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "camera_node     = yolo_seg_root.camera_node:main",
            "processing_node = yolo_seg_root.processing_node:main",
            "yolo_node       = yolo_seg_root.yolo_node:main",
            "visualize_node  = yolo_seg_root.visualize_node:main",
        ],
    },
)
