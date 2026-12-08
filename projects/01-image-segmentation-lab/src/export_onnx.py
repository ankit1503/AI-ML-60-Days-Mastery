"""Optional: export a trained PyTorch checkpoint to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import TinyUNet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/best_model.pt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/segmentation_model.onnx"))
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError("Train the PyTorch model before exporting.")

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = TinyUNet()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image_size = int(checkpoint["image_size"])
    example = torch.zeros(1, 3, image_size, image_size)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        example,
        str(args.output),
        input_names=["image"],
        output_names=["mask_logits"],
        dynamic_axes={
            "image": {0: "batch"},
            "mask_logits": {0: "batch"},
        },
        opset_version=17,
    )
    print(f"Exported ONNX model: {args.output}")
    print(f"Input: image [batch, 3, {image_size}, {image_size}] float32")
    print(f"Output: mask_logits [batch, 1, {image_size}, {image_size}] float32")


if __name__ == "__main__":
    main()
