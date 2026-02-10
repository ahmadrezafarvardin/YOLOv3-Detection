"""
Training and evaluation logic for YOLOv3.

Provides:
    - train_one_epoch(): Single epoch training with gradient clipping
    - evaluate(): Model evaluation on validation set
    - Trainer: Full pipeline with checkpointing, resumption, logging
"""

import os
import json
import time

import torch
import torch.optim as optim

from config import Config
from model import build_yolov3, count_parameters
from losses import build_criterion
from data import get_dataloaders
from utils import (
    set_seed,
    save_checkpoint,
    load_checkpoint,
    detect_and_visualize,
    plot_training_history,
)


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip=10.0):
    """Train for one epoch with gradient clipping."""
    model.train()
    total_loss = 0
    loss_components = {"coord": 0, "obj": 0, "noobj": 0, "class": 0}

    for batch_idx, (images, targets) in enumerate(loader):
        images = images.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss, loss_dict = criterion(outputs, targets)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        total_loss += loss.item()
        for k in loss_components:
            loss_components[k] += loss_dict[k]

        if (batch_idx + 1) % 100 == 0:
            print(f"  Batch [{batch_idx + 1}/{len(loader)}] Loss: {loss.item():.4f}")

    n = len(loader)
    return total_loss / n, {k: v / n for k, v in loss_components.items()}


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0
    loss_components = {"coord": 0, "obj": 0, "noobj": 0, "class": 0}

    for images, targets in loader:
        images = images.to(device)
        outputs = model(images)
        loss, loss_dict = criterion(outputs, targets)

        total_loss += loss.item()
        for k in loss_components:
            loss_components[k] += loss_dict[k]

    n = len(loader)
    return total_loss / n, {k: v / n for k, v in loss_components.items()}


class Trainer:
    """Full training pipeline with checkpointing and resumption."""

    def __init__(self, config=Config):
        self.cfg = config
        self.cfg.make_dirs()
        set_seed(self.cfg.seed)

        self.device = self.cfg.device
        self.model = build_yolov3(self.cfg).to(self.device)
        self.criterion = build_criterion(self.cfg)
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.cfg.epochs,
            eta_min=1e-6,
        )
        self.trainloader, self.valloader = get_dataloaders()

        # State
        self.start_epoch = 0
        self.best_val_loss = float("inf")
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "train_coord": [],
            "train_obj": [],
            "train_noobj": [],
            "train_class": [],
            "lr": [],
        }

    def resume(self):
        """Resume from checkpoint if available."""
        if os.path.exists(self.cfg.checkpoint_path):
            try:
                self.start_epoch, self.history, self.best_val_loss = load_checkpoint(
                    self.cfg.checkpoint_path,
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    self.device,
                )
                self.start_epoch += 1
                print(
                    f"✅ Resumed from epoch {self.start_epoch}, "
                    f"best val: {self.best_val_loss:.4f}"
                )
            except Exception as e:
                print(f"⚠️ Checkpoint load failed: {e}. Training from scratch.")
        else:
            print("No checkpoint found. Training from scratch.")
        return self

    def train(self):
        """Run training loop."""
        total, trainable = count_parameters(self.model)
        print("=" * 70)
        print(f"Device: {self.device}")
        print(f"Parameters: {total:,}")
        print(f"Epochs: {self.start_epoch + 1} → {self.cfg.epochs}")
        print("-" * 70)

        start_time = time.time()

        for epoch in range(self.start_epoch, self.cfg.epochs):
            train_loss, tc = train_one_epoch(
                self.model,
                self.trainloader,
                self.criterion,
                self.optimizer,
                self.device,
                self.cfg.grad_clip,
            )
            val_loss, vc = evaluate(
                self.model,
                self.valloader,
                self.criterion,
                self.device,
            )

            self.scheduler.step()
            lr = self.optimizer.param_groups[0]["lr"]

            # History
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["train_coord"].append(tc["coord"])
            self.history["train_obj"].append(tc["obj"])
            self.history["train_noobj"].append(tc["noobj"])
            self.history["train_class"].append(tc["class"])
            self.history["lr"].append(lr)

            # Best model
            saved = ""
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                torch.save(self.model.state_dict(), self.cfg.best_model_path)
                saved = " ★"

            # Log
            elapsed = time.time() - start_time
            remaining = (
                elapsed / (epoch - self.start_epoch + 1) * (self.cfg.epochs - epoch - 1)
            )
            print(
                f"Epoch [{epoch + 1:2d}/{self.cfg.epochs}] LR: {lr:.6f} | "
                f"Train: {train_loss:.4f} "
                f"(co:{tc['coord']:.3f} ob:{tc['obj']:.3f} "
                f"no:{tc['noobj']:.3f} cl:{tc['class']:.3f}) | "
                f"Val: {val_loss:.4f}{saved} | "
                f"ETA: {remaining / 60:.0f}min"
            )

            # Save history every epoch
            with open(self.cfg.history_path, "w") as f:
                json.dump(self.history, f, indent=2)

            # Checkpoint periodically
            if (epoch + 1) % self.cfg.save_every == 0:
                save_checkpoint(
                    self.cfg.checkpoint_path,
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    epoch,
                    self.history,
                    self.best_val_loss,
                )
                print(f"  💾 Checkpoint saved (epoch {epoch + 1})")

        # Final
        save_checkpoint(
            self.cfg.checkpoint_path,
            self.model,
            self.optimizer,
            self.scheduler,
            self.cfg.epochs - 1,
            self.history,
            self.best_val_loss,
        )
        print("=" * 70)
        print(f"Training complete in {(time.time() - start_time) / 60:.1f} min")
        print(f"Best val loss: {self.best_val_loss:.4f}")

        return self.history
