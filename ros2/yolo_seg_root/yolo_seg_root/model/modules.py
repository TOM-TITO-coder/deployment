"""
modules.py  —  Bundled copy for deployment (self-contained, no workspace deps).

Defines CustomSegmentHead: extends the Ultralytics Segment head by adding
a parallel keypoint regression branch for root/stem point prediction.
"""

import torch
import torch.nn as nn
from ultralytics.nn.modules.head import Segment, Detect
from ultralytics.nn.modules.conv import Conv


class CustomSegmentHead(Segment):
    """
    Custom Segmentation Head with an additional Root Point Regression branch.
    Inherits from Ultralytics Segment Head.

    Architecture::

        Neck Features [P3, P4, P5]
                │
        ┌───────┼───────────┐
        │       │           │
        cv2   cv4         cv5       ← NEW keypoint branch
      (boxes) (masks)   (root pts)
        │       │           │
        └───────┴───────────┘
                │
          Combined Output
    """

    def __init__(self, nc=80, nm=32, npr=256, ch=(), kpt_shape=(1, 2)):
        super().__init__(nc, nm, npr, ch)
        self.kpt_shape = kpt_shape
        self.nk = kpt_shape[0] * kpt_shape[1]  # 1 keypoint × 2 dims = 2

        c4 = max(ch[0] // 4, self.nk)

        # Keypoint head: parallel Conv branch for each FPN stride level
        self.cv5 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c4, 3),
                Conv(c4, c4, 3),
                nn.Conv2d(c4, self.nk, 1)
            ) for x in ch
        )

    def forward(self, x):
        p  = self.proto(x[0])
        bs = p.shape[0]

        # Mask coefficients (standard)
        mc = torch.cat(
            [self.cv4[i](x[i]).view(bs, self.nm, -1) for i in range(self.nl)], 2)

        # Keypoints — compute BEFORE Detect.forward modifies x in-place
        kpt = torch.cat(
            [self.cv5[i](x[i]).view(bs, self.nk, -1) for i in range(self.nl)], -1)

        # Boxes + classes (standard Detect)
        x = Detect.forward(self, x)

        if self.training:
            return x, mc, p, kpt

        # Inference: decode keypoints
        pred_kpt = self.kpts_decode(bs, kpt)
        return (
            (torch.cat([x, mc, pred_kpt], 1), p)
            if self.export
            else (torch.cat([x[0], mc, pred_kpt], 1), (x[1], mc, p, kpt))
        )

    def kpts_decode(self, bs, kpts):
        """Decode raw keypoint logits → pixel coordinates using anchor points."""
        ndim = self.kpt_shape[1]
        y = kpts.clone()
        y[:, 0::ndim] = (y[:, 0::ndim] * 2.0 + (self.anchors[0] - 0.5)) * self.strides
        y[:, 1::ndim] = (y[:, 1::ndim] * 2.0 + (self.anchors[1] - 0.5)) * self.strides
        return y
