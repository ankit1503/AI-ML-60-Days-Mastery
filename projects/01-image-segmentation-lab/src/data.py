"""Generate simple RGB images and their exact binary segmentation masks."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticShapesDataset(Dataset):
    """Create circles and squares with matching foreground masks.

    Each item is deterministic from seed + item index. The same index
    therefore produces the same example between training runs.
    """

    def __init__(self, count: int = 500, image_size: int = 128, seed: int = 7):
        if count <= 0:
            raise ValueError("count must be greater than zero")
        if image_size < 32:
            raise ValueError("image_size must be at least 32")
        self.count = count
        self.image_size = image_size
        self.seed = seed

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0 or index >= self.count:
            raise IndexError(f"index {index} is outside this dataset")

        rng = np.random.default_rng(self.seed + index)
        size = self.image_size

        # Every pixel starts as a dark background with a little variation.
        image = rng.uniform(0.03, 0.22, size=(size, size, 3)).astype(np.float32)
        yy, xx = np.mgrid[0:size, 0:size]

        # Keep the shape away from the image edge so the full object is visible.
        margin = size // 5
        center_x = int(rng.integers(margin, size - margin))
        center_y = int(rng.integers(margin, size - margin))
        shape_mask = np.zeros((size, size), dtype=bool)

        if rng.random() < 0.5:
            # A circle: pixels within the radius are foreground.
            radius = int(rng.integers(size // 10, size // 4))
            shape_mask = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius**2
        else:
            # A square/rectangle: pixels inside both ranges are foreground.
            half_w = int(rng.integers(size // 10, size // 4))
            half_h = int(rng.integers(size // 10, size // 4))
            shape_mask = (
                (np.abs(xx - center_x) <= half_w)
                & (np.abs(yy - center_y) <= half_h)
            )

        # Give the foreground a brighter random RGB colour.
        object_colour = rng.uniform(0.55, 1.0, size=(3,)).astype(np.float32)
        image[shape_mask] = object_colour

        # Add small sensor-like noise, then keep values in [0, 1].
        noise = rng.normal(0.0, 0.025, size=image.shape).astype(np.float32)
        image = np.clip(image + noise, 0.0, 1.0)
        mask = shape_mask.astype(np.float32)

        # NumPy image is HWC; PyTorch Conv2d expects CHW.
        image_tensor = torch.from_numpy(image.transpose(2, 0, 1).copy())
        mask_tensor = torch.from_numpy(mask[None, :, :].copy())
        return image_tensor, mask_tensor
