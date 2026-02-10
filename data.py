"""
COCO dataset for object detection.

Uses COCO val2017 (5000 images) split 80/20 into train/val.
This is a practical compromise for limited compute — the full
COCO train2017 has 118K images.

COCO bounding box format: [x_min, y_min, width, height] in pixels.
YOLO format: [class_id, cx, cy, w, h] normalized to [0, 1].

Augmentations:
    - Random horizontal flip (synchronized with boxes)
    - Color jitter (image only)
"""

import os
import random
import zipfile

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
from pycocotools.coco import COCO

from config import Config


def download_coco(root=None):
    """Download COCO val2017 images and annotations."""
    root = root or Config.data_root
    img_dir = os.path.join(root, "val2017")
    ann_dir = os.path.join(root, "annotations")

    if os.path.exists(img_dir) and os.path.exists(ann_dir):
        print(f"COCO already exists at {root}")
        return

    os.makedirs(root, exist_ok=True)

    # Images
    if not os.path.exists(img_dir):
        print("Downloading COCO val2017 images (~1GB)...")
        os.system(
            f"wget -q --show-progress -O {root}/val2017.zip "
            f"http://images.cocodataset.org/zips/val2017.zip"
        )
        with zipfile.ZipFile(f"{root}/val2017.zip", "r") as z:
            z.extractall(root)
        os.remove(f"{root}/val2017.zip")

    # Annotations
    if not os.path.exists(ann_dir):
        print("Downloading COCO annotations (~241MB)...")
        os.system(
            f"wget -q --show-progress -O {root}/annotations.zip "
            f"http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
        )
        with zipfile.ZipFile(f"{root}/annotations.zip", "r") as z:
            z.extractall(root)
        os.remove(f"{root}/annotations.zip")

    print("✅ COCO dataset ready!")


class COCODetectionDataset(Dataset):
    """
    COCO dataset for object detection.

    Splits val2017 (5000 images) into train/val subsets.
    Converts annotations to YOLO format.

    Args:
        root:     COCO data directory
        split:    'train' (first 80%) or 'val' (last 20%)
        img_size: Square resize dimension
        augment:  Whether to apply training augmentations
    """

    def __init__(self, root=None, split="train", img_size=None, augment=False):
        root = root or Config.data_root
        self.img_size = img_size or Config.img_size
        self.augment = augment
        self.img_dir = os.path.join(root, "val2017")

        ann_file = os.path.join(root, "annotations", "instances_val2017.json")
        self.coco = COCO(ann_file)

        # Filter images with annotations
        all_ids = sorted(self.coco.getImgIds())
        self.img_ids = [
            i for i in all_ids if len(self.coco.getAnnIds(imgIds=i, iscrowd=False)) > 0
        ]

        # Train/val split
        split_point = int(len(self.img_ids) * 0.8)
        if split == "train":
            self.img_ids = self.img_ids[:split_point]
        else:
            self.img_ids = self.img_ids[split_point:]

        # Category ID mapping (COCO IDs are non-contiguous)
        cat_ids = sorted(self.coco.getCatIds())
        self.cat_id_to_idx = {cat_id: idx for idx, cat_id in enumerate(cat_ids)}

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]

        # Load image
        info = self.coco.loadImgs(img_id)[0]
        image = Image.open(os.path.join(self.img_dir, info["file_name"])).convert("RGB")
        img_w, img_h = image.size

        # Load and convert annotations
        anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id, iscrowd=False))

        boxes = []
        for ann in anns:
            if ann["category_id"] not in self.cat_id_to_idx:
                continue
            x, y, w, h = ann["bbox"]
            if w < 1 or h < 1:
                continue

            boxes.append(
                [
                    self.cat_id_to_idx[ann["category_id"]],
                    max(0.001, min(0.999, (x + w / 2) / img_w)),
                    max(0.001, min(0.999, (y + h / 2) / img_h)),
                    max(0.001, min(0.999, w / img_w)),
                    max(0.001, min(0.999, h / img_h)),
                ]
            )

        # Resize
        image = image.resize((self.img_size, self.img_size), Image.BILINEAR)

        # Augment
        if self.augment:
            image, boxes = self._augment(image, boxes)

        # To tensor
        image = transforms.Normalize(Config.image_mean, Config.image_std)(
            transforms.ToTensor()(image)
        )
        targets = (
            torch.tensor(boxes, dtype=torch.float32) if boxes else torch.zeros(0, 5)
        )

        return image, targets

    def _augment(self, image, boxes):
        if random.random() > 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            for i in range(len(boxes)):
                boxes[i][1] = 1.0 - boxes[i][1]

        if random.random() > 0.5:
            image = transforms.ColorJitter(0.3, 0.3, 0.3, 0.1)(image)

        return image, boxes


def collate_fn(batch):
    """Custom collate for variable-length target lists."""
    images, targets = zip(*batch)
    return torch.stack(images, 0), list(targets)


def get_dataloaders(batch_size=None, img_size=None):
    """Create train and val dataloaders."""
    bs = batch_size or Config.batch_size
    size = img_size or Config.img_size

    trainset = COCODetectionDataset(split="train", img_size=size, augment=True)
    valset = COCODetectionDataset(split="val", img_size=size, augment=False)

    trainloader = DataLoader(
        trainset,
        batch_size=bs,
        shuffle=True,
        num_workers=Config.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    valloader = DataLoader(
        valset,
        batch_size=bs,
        shuffle=False,
        num_workers=Config.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    print(f"Train: {len(trainset)} images, {len(trainloader)} batches")
    print(f"Val:   {len(valset)} images, {len(valloader)} batches")
    return trainloader, valloader


if __name__ == "__main__":
    download_coco()
    trainloader, valloader = get_dataloaders()
    images, targets = next(iter(trainloader))
    print(f"Image batch: {images.shape}")
    print(f"Targets: {len(targets)} items, first has {len(targets[0])} boxes")
