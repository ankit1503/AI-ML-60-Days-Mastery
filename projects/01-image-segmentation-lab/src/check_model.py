"""Quick sanity check for generated data and model tensor dimensions."""

import torch

from .data import SyntheticShapesDataset
from .model import TinyUNet


def main() -> None:
    dataset = SyntheticShapesDataset(count=4, image_size=128)
    image, mask = dataset[0]
    print("One image:", tuple(image.shape), image.dtype, image.min().item(), image.max().item())
    print("One mask: ", tuple(mask.shape), mask.dtype, mask.min().item(), mask.max().item())

    batch = torch.stack([dataset[0][0], dataset[1][0]], dim=0)
    model = TinyUNet()
    output = model(batch)
    print("Batch:    ", tuple(batch.shape))
    print("Logits:   ", tuple(output.shape))

    assert tuple(batch.shape) == (2, 3, 128, 128)
    assert tuple(output.shape) == (2, 1, 128, 128)
    print("Sanity check passed.")


if __name__ == "__main__":
    main()
