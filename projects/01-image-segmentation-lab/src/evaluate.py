"""Evaluate segmentation quality using IoU and Dice."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import SyntheticShapesDataset
from .model import TinyUNet


def calculate_binary_metrics(
    prediction: torch.Tensor, target: torch.Tensor
) -> tuple[float, float]:
    """Calculate IoU and Dice for binary tensors containing zeros and ones."""
    prediction = prediction.bool()
    target = target.bool()

    intersection = torch.logical_and(prediction, target).sum().item()
    union = torch.logical_or(prediction, target).sum().item()
    predicted_count = prediction.sum().item()
    target_count = target.sum().item()

    if union == 0:
        return 1.0, 1.0

    iou = intersection / union
    dice_denominator = predicted_count + target_count
    dice = (2.0 * intersection / dice_denominator) if dice_denominator else 1.0
    return iou, dice


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/best_model.pt"))
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}. Run python -m src.train first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    image_size = int(checkpoint["image_size"])

    dataset = SyntheticShapesDataset(args.samples, image_size, seed=900_000)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    model = TinyUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    scores = []
    with torch.no_grad():
        for images, masks in loader:
            logits = model(images.to(device))
            predictions = torch.sigmoid(logits) >= args.threshold
            targets = masks.to(device) >= 0.5

            for prediction, target in zip(predictions, targets):
                scores.append(calculate_binary_metrics(prediction, target))

    mean_iou = sum(score[0] for score in scores) / len(scores)
    mean_dice = sum(score[1] for score in scores) / len(scores)
    print(f"Evaluated images: {len(scores)}")
    print(f"Threshold: {args.threshold:.2f}")
    print(f"Mean IoU:  {mean_iou:.4f}")
    print(f"Mean Dice: {mean_dice:.4f}")


if __name__ == "__main__":
    main()
