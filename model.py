"""
YOLOv3 object detection model.

Architecture:
    1. Darknet-53 backbone — 53-layer residual feature extractor
    2. FPN neck — top-down feature pyramid with lateral connections
    3. Three detection heads — predict at 13×13, 26×26, 52×52 grids

Each detection head outputs:
    (batch, num_anchors × (5 + num_classes), grid_h, grid_w)

    Per anchor: [tx, ty, tw, th, objectness, class_1, ..., class_C]

Bounding box decoding (applied at inference):
    bx = σ(tx) + cx          (center x, relative to grid cell)
    by = σ(ty) + cy          (center y, relative to grid cell)
    bw = pw × exp(tw)        (width, relative to anchor)
    bh = ph × exp(th)        (height, relative to anchor)

References:
    - Redmon & Farhadi, "YOLOv3: An Incremental Improvement", 2018
      https://arxiv.org/abs/1804.02767
    - Redmon & Farhadi, "YOLO9000: Better, Faster, Stronger", CVPR 2017
      (anchor box methodology)
"""

import torch
import torch.nn as nn


# ============================================================
# Building Blocks
# ============================================================


class ConvBN(nn.Module):
    """Conv2d → BatchNorm → LeakyReLU(0.1). The standard YOLO conv block."""

    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """
    Darknet residual: 1×1 bottleneck → 3×3 expansion → skip connection.

    Reduces channels by half with 1×1, restores with 3×3, then adds input.
    More parameter-efficient than ResNet's two 3×3 design.
    """

    def __init__(self, channels):
        super().__init__()
        half = channels // 2
        self.block = nn.Sequential(
            ConvBN(channels, half, kernel_size=1),
            ConvBN(half, channels, kernel_size=3),
        )

    def forward(self, x):
        return x + self.block(x)


class DarknetStage(nn.Module):
    """
    One stage of Darknet-53: stride-2 downsample + N residual blocks.

    Halves spatial dimensions and doubles channels, followed by
    N residual blocks that refine features at the new resolution.
    """

    def __init__(self, in_ch, out_ch, num_blocks):
        super().__init__()
        layers = [ConvBN(in_ch, out_ch, kernel_size=3, stride=2)]
        for _ in range(num_blocks):
            layers.append(ResidualBlock(out_ch))
        self.stage = nn.Sequential(*layers)

    def forward(self, x):
        return self.stage(x)


# ============================================================
# Darknet-53 Backbone
# ============================================================


class Darknet53(nn.Module):
    """
    Darknet-53 feature extractor.

    Returns features at three scales for FPN:
        route_1: (B, 256,  52, 52) — stride 8
        route_2: (B, 512,  26, 26) — stride 16
        route_3: (B, 1024, 13, 13) — stride 32
    """

    def __init__(self):
        super().__init__()
        self.stem = ConvBN(3, 32, kernel_size=3)
        self.stage1 = DarknetStage(32, 64, num_blocks=1)
        self.stage2 = DarknetStage(64, 128, num_blocks=2)
        self.stage3 = DarknetStage(128, 256, num_blocks=8)  # → route_1
        self.stage4 = DarknetStage(256, 512, num_blocks=8)  # → route_2
        self.stage5 = DarknetStage(512, 1024, num_blocks=4)  # → route_3

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        route_1 = self.stage3(x)
        route_2 = self.stage4(route_1)
        route_3 = self.stage5(route_2)
        return route_1, route_2, route_3


# ============================================================
# Detection Neck & Head
# ============================================================


class ConvSet(nn.Module):
    """
    5-conv refinement block: 1×1 → 3×3 → 1×1 → 3×3 → 1×1.

    Used before each detection output. Returns both the final features
    and a branch point (from conv3) used for upsampling to the next scale.
    """

    def __init__(self, in_ch, mid_ch, out_ch):
        super().__init__()
        self.conv1 = ConvBN(in_ch, mid_ch, 1)
        self.conv2 = ConvBN(mid_ch, out_ch, 3)
        self.conv3 = ConvBN(out_ch, mid_ch, 1)  # branch point for FPN
        self.conv4 = ConvBN(mid_ch, out_ch, 3)
        self.conv5 = ConvBN(out_ch, mid_ch, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        branch = self.conv3(x)
        x = self.conv4(branch)
        x = self.conv5(x)
        return x, branch


class DetectionHead(nn.Module):
    """
    Final prediction layer: features → raw YOLO output.

    Output channels = num_anchors × (5 + num_classes).
    No activation — sigmoid/exp applied during decoding.
    """

    def __init__(self, in_ch, num_anchors, num_classes):
        super().__init__()
        out_ch = num_anchors * (5 + num_classes)
        self.conv = nn.Sequential(
            ConvBN(in_ch, in_ch * 2, 3),
            nn.Conv2d(in_ch * 2, out_ch, 1, bias=True),
        )

    def forward(self, x):
        return self.conv(x)


# ============================================================
# Full YOLOv3
# ============================================================


class YOLOv3(nn.Module):
    """
    YOLOv3 object detection model.

    Multi-scale detection at three resolutions:
        Scale 1 (13×13): large objects, large anchors, stride 32
        Scale 2 (26×26): medium objects, stride 16
        Scale 3 (52×52): small objects, small anchors, stride 8

    Total predictions per image:
        13×13×3 + 26×26×3 + 52×52×3 = 10,647 boxes
        → filtered by NMS to ~10-50 final detections

    Args:
        num_classes: Number of object categories (80 for COCO)
        num_anchors: Anchors per scale (default: 3)
    """

    def __init__(self, num_classes=80, num_anchors=3):
        super().__init__()
        self.num_classes = num_classes

        # Backbone
        self.backbone = Darknet53()

        # Scale 1: 13×13
        self.conv_set1 = ConvSet(1024, 512, 1024)
        self.detect1 = DetectionHead(512, num_anchors, num_classes)

        # FPN: upsample scale 1 → scale 2
        self.upsample1 = nn.Sequential(
            ConvBN(512, 256, 1),
            nn.Upsample(scale_factor=2, mode="nearest"),
        )

        # Scale 2: 26×26 (256 upsampled + 512 route_2 = 768)
        self.conv_set2 = ConvSet(768, 256, 512)
        self.detect2 = DetectionHead(256, num_anchors, num_classes)

        # FPN: upsample scale 2 → scale 3
        self.upsample2 = nn.Sequential(
            ConvBN(256, 128, 1),
            nn.Upsample(scale_factor=2, mode="nearest"),
        )

        # Scale 3: 52×52 (128 upsampled + 256 route_1 = 384)
        self.conv_set3 = ConvSet(384, 128, 256)
        self.detect3 = DetectionHead(128, num_anchors, num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="leaky_relu"
                )
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Args:
            x: (B, 3, 416, 416)
        Returns:
            List of 3 raw prediction tensors, one per scale.
        """
        route_1, route_2, route_3 = self.backbone(x)

        # Scale 1: 13×13
        x, branch1 = self.conv_set1(route_3)
        out1 = self.detect1(x)

        # Scale 2: 26×26
        x = self.upsample1(branch1)
        x = torch.cat([x, route_2], dim=1)
        x, branch2 = self.conv_set2(x)
        out2 = self.detect2(x)

        # Scale 3: 52×52
        x = self.upsample2(branch2)
        x = torch.cat([x, route_1], dim=1)
        x, _ = self.conv_set3(x)
        out3 = self.detect3(x)

        return [out1, out2, out3]


# ============================================================
# Factory & Utilities
# ============================================================


def build_yolov3(cfg):
    """Build YOLOv3 from config."""
    return YOLOv3(num_classes=cfg.num_classes)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    model = YOLOv3(num_classes=80)
    x = torch.randn(2, 3, 416, 416)
    outputs = model(x)

    print("YOLOv3 Architecture Test")
    print(f"Input: {x.shape}")
    for i, out in enumerate(outputs):
        grid = out.shape[-1]
        print(f"Scale {i + 1}: {out.shape} → {grid}×{grid} grid, stride {416 // grid}")

    total, trainable = count_parameters(model)
    print(f"Parameters: {total:,} total, {trainable:,} trainable")

    loss = sum(o.sum() for o in outputs)
    loss.backward()
    dead = [n for n, p in model.named_parameters() if p.grad is None]
    print(
        f"Gradient check: {'✓ all layers OK' if not dead else f'⚠️ {len(dead)} dead layers'}"
    )
