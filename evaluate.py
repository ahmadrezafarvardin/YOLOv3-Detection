"""
Standalone evaluation and visualization for trained YOLOv3.

Usage:
    python evaluate.py
    python evaluate.py --checkpoint path/to/model.pth
    python evaluate.py --visualize --threshold 0.05
"""

import argparse

import torch

from config import Config
from model import build_yolov3
from data import COCODetectionDataset
from utils import detect_and_visualize, decode_predictions

import random
import numpy as np


def load_model(checkpoint_path=None):
    path = checkpoint_path or Config.best_model_path
    model = build_yolov3(Config).to(Config.device)
    model.load_state_dict(torch.load(path, map_location=Config.device))
    model.eval()
    print(f"Model loaded from: {path}")
    return model


@torch.no_grad()
def diagnose_predictions(model, dataset, device, n=5):
    """Analyze raw prediction statistics."""
    model.eval()

    for i in range(n):
        idx = random.randint(0, len(dataset) - 1)
        image, gt = dataset[idx]
        outputs = model(image.unsqueeze(0).to(device))

        print(f"\n--- Image {idx} (GT: {len(gt)} objects) ---")

        for scale_idx, out in enumerate(outputs):
            anchor_idxs = Config.anchor_masks[scale_idx]
            scale_anchors = [Config.anchors[j] for j in anchor_idxs]
            decoded = decode_predictions(
                out,
                scale_anchors,
                Config.num_classes,
                Config.img_size,
                device,
            )

            obj = decoded[0, :, 4]
            cls = decoded[0, :, 5:].max(dim=1)[0]
            combined = obj * cls
            grid = out.shape[-1]

            print(
                f"  Scale {scale_idx + 1} ({grid}×{grid}): "
                f"obj_max={obj.max():.4f} cls_max={cls.max():.4f} "
                f"combined_max={combined.max():.4f} "
                f"boxes>0.01: {(combined > 0.01).sum().item()}"
            )


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLOv3")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("-n", type=int, default=5)
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    dataset = COCODetectionDataset(split="val", augment=False)

    if args.diagnose:
        diagnose_predictions(model, dataset, Config.device, n=args.n)

    if args.visualize:
        for thresh in [0.1, 0.05, 0.01]:
            print(f"\nThreshold: {thresh}")
            detect_and_visualize(
                model,
                dataset,
                Config.device,
                n=args.n,
                conf_thresh=thresh,
            )


if __name__ == "__main__":
    main()
