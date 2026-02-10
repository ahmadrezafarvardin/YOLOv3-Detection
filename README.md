# YOLOv3 Object Detection — PyTorch Implementation from Scratch

A PyTorch implementation of
[YOLOv3](https://arxiv.org/abs/1804.02767) trained on COCO,
built entirely from scratch without pretrained weights.

<!-- ![Training Curves](results/training_curves.png) -->

## Results

Training from scratch on COCO val2017 subset (4K images, 30 epochs):

| Component | Epoch 1 | Epoch 30 | Reduction |
|-----------|---------|----------|-----------|
| **Total Loss** | **99.6** | **~32** | **68%** |
| Coord Loss | 47.4 | ~9.5 | 80% |
| Obj Loss | 14.0 | ~9.8 | 30% |
| NoObj Loss | 17.3 | ~2.9 | 83% |
| Class Loss | 20.9 | ~11.3 | 46% |

**Model:** 61.9M parameters | **Training time:** ~3 hours (Colab T4)

### Training Conditions vs Original Paper

| | This Implementation | Original YOLOv3 |
|---|---|---|
| Training images | 4,000 | 118,000 |
| Epochs | 30 | ~300 equivalent |
| Backbone | From scratch | Pretrained on ImageNet |
| Hardware | 1× T4 GPU, 3 hours | 8× GPU, ~1 week |
| Purpose | Architecture demonstration | State-of-the-art |

## Architecture

```
Input (3×416×416)
│
├── Darknet-53 Backbone
│   ├── Stem: Conv(3→32)
│   ├── Stage 1: ↓2, 64ch,  1 residual block
│   ├── Stage 2: ↓2, 128ch, 2 residual blocks
│   ├── Stage 3: ↓2, 256ch, 8 residual blocks  ──→ route_1 (52×52)
│   ├── Stage 4: ↓2, 512ch, 8 residual blocks  ──→ route_2 (26×26)
│   └── Stage 5: ↓2, 1024ch, 4 residual blocks ──→ route_3 (13×13)
│
├── FPN Neck + Detection Heads
│   ├── Scale 1: ConvSet(1024) → Detect(13×13)  ← large objects
│   │     ↓ upsample + concat(route_2)
│   ├── Scale 2: ConvSet(768)  → Detect(26×26)  ← medium objects
│   │     ↓ upsample + concat(route_1)
│   └── Scale 3: ConvSet(384)  → Detect(52×52)  ← small objects
│
└── Output: 10,647 raw predictions → NMS → final detections
```

### Bounding Box Prediction Math

```
bx = σ(tx) + cx        center x (grid cell offset)
by = σ(ty) + cy        center y (grid cell offset)
bw = pw · exp(tw)      width  (relative to anchor)
bh = ph · exp(th)      height (relative to anchor)
obj = σ(to)            objectness score
cls_i = σ(ci)          class probability (multi-label)
```

### Loss Function

```
L = 5·MSE(box) + 1·BCE(obj) + 0.5·BCE(noobj) + 1·BCE(class)
```

## Project Structure

```
├── config.py      # All hyperparameters, anchors, paths
├── model.py       # Darknet-53 + FPN + detection heads
├── losses.py      # Multi-scale YOLO loss with stability fixes
├── data.py        # COCO dataset loading and augmentation
├── utils.py       # IoU, NMS, decoding, visualization, checkpoints
├── train.py       # Training loop with resumption support
├── evaluate.py    # Evaluation and prediction diagnostics
├── main.py        # CLI entry point
└── notebooks/
    └── demo.ipynb # Interactive notebook
```

## Quick Start

### Install

```bash
git clone https://github.com/ahmadrezafarvardin/yolov3-detection.git
cd yolov3-detection
pip install -r requirements.txt
```

### Train

```bash
# Download COCO + train (auto-resumes if interrupted)
python main.py

# Custom settings
python main.py --epochs 50 --batch-size 16 --lr 5e-4

# Fresh start (ignore previous checkpoint)
python main.py --fresh --epochs 40
```

### Evaluate

```bash
python evaluate.py --visualize --diagnose --threshold 0.05
```

### Plot saved results

```bash
python main.py --plot-only
```

## Key Implementation Details

### Stability Fix
The original loss can explode due to `exp(tw)` producing extreme values.
We clamp both predictions and targets to `[-5, 5]` and normalize the
no-object loss by its own count rather than by number of ground truth boxes.

### Resumable Training
Checkpoints (model + optimizer + scheduler + history) are saved every 3 epochs
to Google Drive. Training automatically resumes from the latest checkpoint.

### Multi-Scale Detection
9 anchor boxes clustered by k-means, split across 3 detection scales.
Each scale uses 3 anchors matched to objects by shape IoU.

## What This Demonstrates

- Complete Darknet-53 backbone (53 convolutional layers)
- Feature Pyramid Network for multi-scale detection
- Anchor-based bounding box prediction with exact YOLOv3 math
- Multi-component loss function (coordinate + objectness + classification)
- Non-Maximum Suppression with per-class handling
- COCO dataset integration with format conversion
- Gradient clipping for training stability
- Checkpointing and training resumption

## References

- Redmon & Farhadi, ["YOLOv3: An Incremental Improvement"](https://arxiv.org/abs/1804.02767), 2018
- Redmon & Farhadi, ["YOLO9000: Better, Faster, Stronger"](https://arxiv.org/abs/1612.08242), CVPR 2017
- Lin et al., ["Feature Pyramid Networks"](https://arxiv.org/abs/1612.03144), CVPR 2017
