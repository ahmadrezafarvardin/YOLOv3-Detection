"""
YOLOv3 configuration.

All hyperparameters, anchor definitions, paths, and dataset constants.
Modify this file to run experiments.

Anchor boxes were determined by k-means clustering on COCO bounding boxes
(see the YOLOv2 paper for the methodology). The 9 anchors are split across
3 detection scales:
    Scale 1 (13×13): largest anchors  → detect large objects
    Scale 2 (26×26): medium anchors   → detect medium objects
    Scale 3 (52×52): smallest anchors → detect small objects
"""

import torch
import os


class Config:
    # ---- Image ----
    img_size: int = 416  # must be multiple of 32

    # ---- Dataset: COCO ----
    num_classes: int = 80
    data_root: str = "./data/coco"

    class_names = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
        "truck", "boat", "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
        "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
        "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
        "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv",
        "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    ]

    # ---- Anchors (from YOLOv3 paper, scaled for 416 input) ----
    anchors = [
        (10, 13), (16, 30), (33, 23),       # small  → Scale 3 (52×52)
        (30, 61), (62, 45), (59, 119),       # medium → Scale 2 (26×26)
        (116, 90), (156, 198), (373, 326),   # large  → Scale 1 (13×13)
    ]

    anchor_masks = {
        0: [6, 7, 8],  # scale 1: 13×13
        1: [3, 4, 5],  # scale 2: 26×26
        2: [0, 1, 2],  # scale 3: 52×52
    }

    grid_sizes = [img_size // 32, img_size // 16, img_size // 8]

    # ---- Training ----
    epochs: int = 30
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 5e-4
    grad_clip: float = 10.0

    # ---- Loss weights ----
    lambda_coord: float = 5.0
    lambda_obj: float = 1.0
    lambda_noobj: float = 0.5
    lambda_class: float = 1.0

    # ---- NMS ----
    conf_threshold: float = 0.5
    nms_threshold: float = 0.45

    # ---- Normalization ----
    image_mean = [0.485, 0.456, 0.406]
    image_std = [0.229, 0.224, 0.225]

    # ---- Paths ----
    checkpoint_dir: str = "./checkpoints"
    results_dir: str = "./results"
    checkpoint_path: str = os.path.join(checkpoint_dir, "checkpoint.pth")
    best_model_path: str = os.path.join(checkpoint_dir, "yolov3_best.pth")
    history_path: str = os.path.join(results_dir, "history.json")
    plot_path: str = os.path.join(results_dir, "training_curves.png")

    # ---- Device ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Misc ----
    seed: int = 42
    num_workers: int = 2
    save_every: int = 3  # checkpoint every N epochs

    @classmethod
    def make_dirs(cls):
        os.makedirs(cls.checkpoint_dir, exist_ok=True)
        os.makedirs(cls.results_dir, exist_ok=True)

    @classmethod
    def summary(cls):
        print("=" * 60)
        print("YOLOv3 Configuration")
        print("=" * 60)
        for key, value in sorted(vars(cls).items()):
            if not key.startswith("_") and not callable(value):
                print(f"  {key:20s}: {value}")
        print("=" * 60)