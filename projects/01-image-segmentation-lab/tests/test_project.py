import unittest

import torch

from src.data import SyntheticShapesDataset
from src.evaluate import calculate_binary_metrics
from src.model import TinyUNet


class SegmentationProjectTests(unittest.TestCase):
    def test_dataset_returns_expected_shapes_and_ranges(self):
        dataset = SyntheticShapesDataset(count=3, image_size=64, seed=10)
        image, mask = dataset[0]

        self.assertEqual(tuple(image.shape), (3, 64, 64))
        self.assertEqual(tuple(mask.shape), (1, 64, 64))
        self.assertTrue(torch.all(image >= 0.0).item())
        self.assertTrue(torch.all(image <= 1.0).item())
        self.assertTrue(torch.all((mask == 0.0) | (mask == 1.0)).item())

    def test_model_preserves_spatial_size(self):
        model = TinyUNet()
        images = torch.randn(2, 3, 64, 64)
        logits = model(images)
        self.assertEqual(tuple(logits.shape), (2, 1, 64, 64))

    def test_metrics_for_known_masks(self):
        target = torch.tensor([[[1, 1], [0, 0]]], dtype=torch.float32)
        prediction = torch.tensor([[[1, 0], [1, 0]]], dtype=torch.float32)
        iou, dice = calculate_binary_metrics(prediction, target)

        self.assertAlmostEqual(iou, 1.0 / 3.0, places=6)
        self.assertAlmostEqual(dice, 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
