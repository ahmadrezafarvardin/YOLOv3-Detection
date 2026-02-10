"""
Main entry point for YOLOv3 training.

Usage:
    python main.py                    # train (resumes if checkpoint exists)
    python main.py --epochs 40        # override epochs
    python main.py --fresh            # ignore checkpoint, train from scratch
    python main.py --plot-only        # plot saved history
    python main.py --evaluate         # evaluate best model
"""

import argparse
import os

from config import Config
from train import Trainer
from evaluate import load_model, diagnose_predictions
from data import download_coco, COCODetectionDataset
from utils import plot_training_history, detect_and_visualize


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train YOLOv3 on COCO",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--fresh", action="store_true", help="Train from scratch")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def apply_overrides(args):
    if args.epochs is not None:
        Config.epochs = args.epochs
    if args.batch_size is not None:
        Config.batch_size = args.batch_size
    if args.lr is not None:
        Config.lr = args.lr
    if args.seed is not None:
        Config.seed = args.seed


def main():
    args = parse_args()

    if args.plot_only:
        import json

        with open(Config.history_path) as f:
            history = json.load(f)
        plot_training_history(history)
        return

    if args.evaluate:
        model = load_model()
        dataset = COCODetectionDataset(split="val", augment=False)
        diagnose_predictions(model, dataset, Config.device)
        for thresh in [0.1, 0.05, 0.01]:
            detect_and_visualize(model, dataset, Config.device, n=4, conf_thresh=thresh)
        return

    apply_overrides(args)
    Config.summary()

    # Download data
    download_coco()

    # Delete checkpoint if fresh start
    if args.fresh and os.path.exists(Config.checkpoint_path):
        os.remove(Config.checkpoint_path)
        print("Deleted old checkpoint for fresh start.")

    # Train
    trainer = Trainer()
    if not args.fresh:
        trainer.resume()

    history = trainer.train()
    plot_training_history(history, save_path=Config.plot_path)


if __name__ == "__main__":
    main()
