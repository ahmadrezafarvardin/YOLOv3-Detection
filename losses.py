"""
YOLOv3 loss function.

The loss has four components computed at each of the 3 detection scales:

    L = λ_coord · L_coord + λ_obj · L_obj + λ_noobj · L_noobj + λ_class · L_class

Where:
    L_coord: MSE on (σ(tx), σ(ty), tw, th) for cells assigned to a GT box
    L_obj:   BCE on objectness for positive cells (should predict 1)
    L_noobj: BCE on objectness for negative cells (should predict 0)
    L_class: BCE on class predictions for positive cells (multi-label)

Assignment strategy:
    - For each GT box, the anchor with highest shape-IoU is responsible
    - Anchors with IoU > 0.5 to any GT but not the best are ignored
    - All other anchors are negative (penalized for predicting objects)

Stability notes:
    - tw, th predictions and targets are clamped to [-5, 5] to prevent
      exp() overflow (exp(5) ≈ 148, exp(10) ≈ 22026)
    - NoObj loss is normalized by count rather than num_GT to prevent
      gradient scale mismatch
"""

import torch
import torch.nn as nn

from utils import compute_iou, xywh_to_xyxy


class YOLOv3Loss(nn.Module):
    """
    Multi-scale YOLOv3 loss function.

    Args:
        anchors:       All 9 anchor boxes as (w, h) tuples
        anchor_masks:  Dict mapping scale_idx → list of 3 anchor indices
        num_classes:   Number of object categories
        img_size:      Input image size
        lambda_coord:  Weight for coordinate regression loss
        lambda_obj:    Weight for positive objectness loss
        lambda_noobj:  Weight for negative objectness loss
        lambda_class:  Weight for classification loss
    """

    def __init__(
        self,
        anchors,
        anchor_masks,
        num_classes=80,
        img_size=416,
        lambda_coord=5.0,
        lambda_obj=1.0,
        lambda_noobj=0.5,
        lambda_class=1.0,
    ):
        super().__init__()
        self.anchors = anchors
        self.anchor_masks = anchor_masks
        self.num_classes = num_classes
        self.img_size = img_size
        self.lambda_coord = lambda_coord
        self.lambda_obj = lambda_obj
        self.lambda_noobj = lambda_noobj
        self.lambda_class = lambda_class
        self.mse = nn.MSELoss(reduction="none")
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, predictions, targets):
        """
        Args:
            predictions: List of 3 raw tensors from YOLOv3
            targets: List of (N, 5) tensors per image [class, cx, cy, w, h] normalized

        Returns:
            total_loss: Scalar loss
            loss_dict: Component losses for logging
        """
        total_loss = 0
        loss_dict = {"coord": 0, "obj": 0, "noobj": 0, "class": 0}

        for scale_idx, pred in enumerate(predictions):
            anchor_idxs = self.anchor_masks[scale_idx]
            scale_anchors = [self.anchors[i] for i in anchor_idxs]
            loss, ld = self._compute_scale_loss(pred, targets, scale_anchors)
            total_loss += loss
            for k in loss_dict:
                loss_dict[k] += ld[k]

        return total_loss, loss_dict

    def _compute_scale_loss(self, pred, targets, scale_anchors):
        device = pred.device
        batch_size = pred.size(0)
        grid_size = pred.size(-1)
        stride = self.img_size / grid_size
        num_anchors = len(scale_anchors)
        bbox_attrs = 5 + self.num_classes

        # Reshape: (B, A*(5+C), S, S) → (B, A, S, S, 5+C)
        pred = pred.view(batch_size, num_anchors, bbox_attrs, grid_size, grid_size)
        pred = pred.permute(0, 1, 3, 4, 2).contiguous()

        # Build target tensors
        obj_mask = torch.zeros(
            batch_size,
            num_anchors,
            grid_size,
            grid_size,
            device=device,
            dtype=torch.bool,
        )
        noobj_mask = torch.ones(
            batch_size,
            num_anchors,
            grid_size,
            grid_size,
            device=device,
            dtype=torch.bool,
        )
        tx = torch.zeros_like(obj_mask, dtype=torch.float)
        ty = torch.zeros_like(tx)
        tw = torch.zeros_like(tx)
        th = torch.zeros_like(tx)
        tcls = torch.zeros(
            batch_size,
            num_anchors,
            grid_size,
            grid_size,
            self.num_classes,
            device=device,
        )

        # Anchor dimensions in grid coordinates
        anchor_w = (
            torch.tensor([a[0] for a in scale_anchors], device=device).float() / stride
        )
        anchor_h = (
            torch.tensor([a[1] for a in scale_anchors], device=device).float() / stride
        )

        num_gt = 0

        for b in range(batch_size):
            if targets[b] is None or len(targets[b]) == 0:
                continue

            target = targets[b].to(device)
            gx = target[:, 1] * grid_size
            gy = target[:, 2] * grid_size
            gw = target[:, 3] * grid_size
            gh = target[:, 4] * grid_size
            gi = gx.long().clamp(0, grid_size - 1)
            gj = gy.long().clamp(0, grid_size - 1)

            # Find best anchor by shape IoU
            gt_box = torch.zeros(len(target), 4, device=device)
            gt_box[:, 2] = gw
            gt_box[:, 3] = gh
            anchor_box = torch.zeros(num_anchors, 4, device=device)
            anchor_box[:, 2] = anchor_w
            anchor_box[:, 3] = anchor_h
            ious = compute_iou(xywh_to_xyxy(gt_box), xywh_to_xyxy(anchor_box))
            best_anchor = ious.argmax(dim=1)

            for t_idx in range(len(target)):
                a = best_anchor[t_idx]
                gi_t, gj_t = gi[t_idx], gj[t_idx]

                obj_mask[b, a, gj_t, gi_t] = True
                noobj_mask[b, a, gj_t, gi_t] = False

                tx[b, a, gj_t, gi_t] = gx[t_idx] - gi_t.float()
                ty[b, a, gj_t, gi_t] = gy[t_idx] - gj_t.float()
                tw[b, a, gj_t, gi_t] = torch.log(
                    (gw[t_idx] / anchor_w[a]).clamp(min=1e-6)
                ).clamp(-5, 5)
                th[b, a, gj_t, gi_t] = torch.log(
                    (gh[t_idx] / anchor_h[a]).clamp(min=1e-6)
                ).clamp(-5, 5)

                cls_id = target[t_idx, 0].long()
                tcls[b, a, gj_t, gi_t, cls_id] = 1.0
                num_gt += 1

                # Ignore high-IoU non-best anchors
                for a2 in range(num_anchors):
                    if a2 != a and ious[t_idx, a2] > 0.5:
                        noobj_mask[b, a2, gj_t, gi_t] = False

        # Compute losses
        n_obj = max(num_gt, 1)

        if obj_mask.sum() > 0:
            pred_tx = torch.sigmoid(pred[..., 0][obj_mask])
            pred_ty = torch.sigmoid(pred[..., 1][obj_mask])
            pred_tw = pred[..., 2][obj_mask].clamp(-5, 5)
            pred_th = pred[..., 3][obj_mask].clamp(-5, 5)

            loss_coord = (
                self.lambda_coord
                * (
                    self.mse(pred_tx, tx[obj_mask]).sum()
                    + self.mse(pred_ty, ty[obj_mask]).sum()
                    + self.mse(pred_tw, tw[obj_mask]).sum()
                    + self.mse(pred_th, th[obj_mask]).sum()
                )
                / n_obj
            )

            loss_obj = (
                self.bce(
                    pred[..., 4][obj_mask],
                    torch.ones_like(pred[..., 4][obj_mask]),
                ).sum()
                * self.lambda_obj
                / n_obj
            )

            loss_cls = (
                self.bce(
                    pred[..., 5:][obj_mask],
                    tcls[obj_mask],
                ).sum()
                * self.lambda_class
                / n_obj
            )
        else:
            loss_coord = loss_obj = loss_cls = torch.tensor(0.0, device=device)

        if noobj_mask.sum() > 0:
            loss_noobj = (
                self.bce(
                    pred[..., 4][noobj_mask],
                    torch.zeros_like(pred[..., 4][noobj_mask]),
                ).sum()
                * self.lambda_noobj
                / noobj_mask.sum().float().clamp(min=1)
            )
        else:
            loss_noobj = torch.tensor(0.0, device=device)

        total = loss_coord + loss_obj + loss_noobj + loss_cls

        return total, {
            "coord": loss_coord.item(),
            "obj": loss_obj.item(),
            "noobj": loss_noobj.item(),
            "class": loss_cls.item(),
        }


def build_criterion(cfg):
    """Build loss function from config."""
    return YOLOv3Loss(
        anchors=cfg.anchors,
        anchor_masks=cfg.anchor_masks,
        num_classes=cfg.num_classes,
        img_size=cfg.img_size,
        lambda_coord=cfg.lambda_coord,
        lambda_obj=cfg.lambda_obj,
        lambda_noobj=cfg.lambda_noobj,
        lambda_class=cfg.lambda_class,
    )
