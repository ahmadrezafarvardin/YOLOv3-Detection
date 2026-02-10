"""
Utility functions for YOLOv3.

Provides:
    - IoU computation
    - Bounding box format conversion
    - Prediction decoding (raw → boxes)
    - Non-Maximum Suppression
    - Checkpointing
    - Visualization
    - Plotting
"""

import os
import json
import random

import numpy as np
import torch
import torchvision
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from config import Config


# ============================================================
# Reproducibility
# ============================================================


def set_seed(seed=None):
    seed = seed or Config.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# Bounding Box Operations
# ============================================================


def xywh_to_xyxy(boxes):
    """Convert [cx, cy, w, h] → [x1, y1, x2, y2]."""
    result = boxes.clone()
    result[..., 0] = boxes[..., 0] - boxes[..., 2] / 2
    result[..., 1] = boxes[..., 1] - boxes[..., 3] / 2
    result[..., 2] = boxes[..., 0] + boxes[..., 2] / 2
    result[..., 3] = boxes[..., 1] + boxes[..., 3] / 2
    return result


def compute_iou(box1, box2):
    """
    Compute IoU between two sets of boxes in [x1, y1, x2, y2] format.

    Args:
        box1: (N, 4)
        box2: (M, 4)
    Returns:
        (N, M) IoU matrix
    """
    x1 = torch.max(box1[:, 0].unsqueeze(1), box2[:, 0].unsqueeze(0))
    y1 = torch.max(box1[:, 1].unsqueeze(1), box2[:, 1].unsqueeze(0))
    x2 = torch.min(box1[:, 2].unsqueeze(1), box2[:, 2].unsqueeze(0))
    y2 = torch.min(box1[:, 3].unsqueeze(1), box2[:, 3].unsqueeze(0))

    intersection = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    union = area1.unsqueeze(1) + area2.unsqueeze(0) - intersection

    return intersection / (union + 1e-6)


# ============================================================
# Prediction Decoding
# ============================================================


def decode_predictions(raw_output, anchors, num_classes, img_size, device):
    """
    Decode raw YOLO output into bounding boxes.

    Applies:
        bx = σ(tx) + cx,  by = σ(ty) + cy
        bw = pw·exp(tw),   bh = ph·exp(th)
        objectness = σ(to), class_i = σ(ci)

    Args:
        raw_output: (B, A*(5+C), S, S)
        anchors: List of (w, h) for this scale
        num_classes: Number of classes
        img_size: Input image size
        device: torch device

    Returns:
        (B, S*S*A, 5+C) decoded predictions in pixel coordinates
    """
    B = raw_output.size(0)
    S = raw_output.size(-1)
    stride = img_size // S
    A = len(anchors)
    attrs = 5 + num_classes

    pred = raw_output.view(B, A, attrs, S, S).permute(0, 1, 3, 4, 2).contiguous()

    gy, gx = torch.meshgrid(
        torch.arange(S, device=device),
        torch.arange(S, device=device),
        indexing="ij",
    )
    gx = gx.float().unsqueeze(0).unsqueeze(0)
    gy = gy.float().unsqueeze(0).unsqueeze(0)

    aw = torch.tensor([a[0] for a in anchors], device=device).float().view(1, A, 1, 1)
    ah = torch.tensor([a[1] for a in anchors], device=device).float().view(1, A, 1, 1)

    pred[..., 0] = (torch.sigmoid(pred[..., 0]) + gx) * stride
    pred[..., 1] = (torch.sigmoid(pred[..., 1]) + gy) * stride
    pred[..., 2] = torch.exp(pred[..., 2].clamp(max=10)) * aw
    pred[..., 3] = torch.exp(pred[..., 3].clamp(max=10)) * ah
    pred[..., 4] = torch.sigmoid(pred[..., 4])
    pred[..., 5:] = torch.sigmoid(pred[..., 5:])

    return pred.view(B, -1, attrs)


def non_max_suppression(predictions, conf_threshold=0.5, nms_threshold=0.45):
    """
    Filter detections using confidence threshold and NMS.

    Returns:
        List of (num_dets, 7) tensors: [x1, y1, x2, y2, conf, cls_score, cls_id]
    """
    results = []

    for i in range(predictions.size(0)):
        pred = predictions[i]
        class_scores, class_ids = pred[:, 5:].max(dim=1)
        scores = pred[:, 4] * class_scores

        mask = scores > conf_threshold
        if mask.sum() == 0:
            results.append(torch.zeros(0, 7, device=predictions.device))
            continue

        pred = pred[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]
        class_scores = class_scores[mask]

        boxes_xyxy = xywh_to_xyxy(pred[:, :4])

        # Per-class NMS via coordinate offset trick
        offsets = class_ids.float() * (boxes_xyxy.max() + 1)
        keep = torchvision.ops.nms(
            boxes_xyxy + offsets.unsqueeze(1), scores, nms_threshold
        )

        results.append(
            torch.cat(
                [
                    boxes_xyxy[keep],
                    scores[keep, None],
                    class_scores[keep, None],
                    class_ids[keep, None].float(),
                ],
                dim=1,
            )
        )

    return results


# ============================================================
# Checkpointing
# ============================================================


def save_checkpoint(path, model, optimizer, scheduler, epoch, history, best_val_loss):
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "history": history,
            "best_val_loss": best_val_loss,
        },
        path,
    )


def load_checkpoint(path, model, optimizer, scheduler, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["epoch"], ckpt["history"], ckpt["best_val_loss"]


# ============================================================
# Visualization
# ============================================================


def _denormalize(tensor):
    mean = torch.tensor(Config.image_mean).view(3, 1, 1)
    std = torch.tensor(Config.image_std).view(3, 1, 1)
    return (tensor.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


@torch.no_grad()
def detect_and_visualize(
    model, dataset, device, n=4, conf_thresh=0.1, nms_thresh=0.45, save_path=None
):
    """Run detection and visualize results."""
    model.eval()
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 7))
    if n == 1:
        axes = [axes]

    colors = plt.cm.tab20(np.linspace(0, 1, 20))
    indices = random.sample(range(len(dataset)), n)

    for col, idx in enumerate(indices):
        image, gt = dataset[idx]
        outputs = model(image.unsqueeze(0).to(device))

        all_preds = []
        for scale_idx, out in enumerate(outputs):
            anchor_idxs = Config.anchor_masks[scale_idx]
            scale_anchors = [Config.anchors[i] for i in anchor_idxs]
            decoded = decode_predictions(
                out, scale_anchors, Config.num_classes, Config.img_size, device
            )
            all_preds.append(decoded)
        all_preds = torch.cat(all_preds, dim=1)

        detections = non_max_suppression(all_preds, conf_thresh, nms_thresh)[0]

        img_np = _denormalize(image)
        axes[col].imshow(img_np)

        if len(detections) > 0:
            for det in detections:
                x1, y1, x2, y2, conf, _, cls_id = det.tolist()
                cls_id = int(cls_id)
                color = colors[cls_id % 20]

                rect = patches.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    linewidth=2,
                    edgecolor=color,
                    facecolor="none",
                )
                axes[col].add_patch(rect)
                axes[col].text(
                    x1,
                    y1 - 3,
                    f"{Config.class_names[cls_id]} {conf:.2f}",
                    color="white",
                    fontsize=7,
                    fontweight="bold",
                    bbox=dict(facecolor=color, alpha=0.8, pad=1),
                )

        axes[col].axis("off")
        axes[col].set_title(f"GT: {len(gt)} | Det: {len(detections)}")

    plt.suptitle("YOLOv3 Detections", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_training_history(history, save_path=None):
    """Plot loss curves."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epochs = range(1, len(history["train_loss"]) + 1)

    # Total loss
    axes[0, 0].plot(epochs, history["train_loss"], label="Train", linewidth=1.5)
    val_clean = [min(v, max(history["train_loss"]) * 3) for v in history["val_loss"]]
    axes[0, 0].plot(epochs, val_clean, label="Val", linewidth=1.5)
    axes[0, 0].set_title("Total Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Components
    axes[0, 1].plot(epochs, history["train_coord"], label="Coord")
    axes[0, 1].plot(epochs, history["train_obj"], label="Obj")
    axes[0, 1].plot(epochs, history["train_class"], label="Class")
    axes[0, 1].set_title("Loss Components")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # NoObj
    axes[1, 0].plot(epochs, history["train_noobj"], color="red")
    axes[1, 0].set_title("No-Object Loss")
    axes[1, 0].grid(True, alpha=0.3)

    # LR
    axes[1, 1].plot(epochs, history["lr"], color="green")
    axes[1, 1].set_title("Learning Rate")
    axes[1, 1].grid(True, alpha=0.3)

    for ax in axes.flat:
        ax.set_xlabel("Epoch")

    best_val = min(history["val_loss"])
    plt.suptitle(
        f"YOLOv3 Training ({len(epochs)} epochs, best val: {best_val:.2f})",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()

    save_path = save_path or Config.plot_path
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
