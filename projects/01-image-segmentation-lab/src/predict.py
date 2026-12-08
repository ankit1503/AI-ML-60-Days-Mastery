"""Visualize one model prediction beside its input and correct mask."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from .data import SyntheticShapesDataset
from .model import TinyUNet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/best_model.pt"))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError("Train the model first; checkpoint does not exist.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    dataset = SyntheticShapesDataset(
        count=max(args.index + 1, 1),
        image_size=int(checkpoint["image_size"]),
        seed=900_000,
    )
    image, target = dataset[args.index]

    model = TinyUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(image.unsqueeze(0).to(device))
        probability = torch.sigmoid(logits)[0, 0].cpu()
        prediction = (probability >= args.threshold).float()

    image_hwc = image.permute(1, 2, 0).numpy()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image_hwc)
    axes[0].set_title("Input image")
    axes[1].imshow(target[0].numpy(), cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Correct mask")
    axes[2].imshow(prediction.numpy(), cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Predicted mask")

    for axis in axes:
        axis.axis("off")

    fig.tight_layout()
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.save, dpi=150)
        print(f"Saved prediction figure: {args.save}")
    plt.show()


if __name__ == "__main__":
    main()
