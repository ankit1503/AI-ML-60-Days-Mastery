"""A small U-Net-style neural network for binary image segmentation."""

from __future__ import annotations

import torch
from torch import nn


class DoubleConv(nn.Module):
    """Two convolution -> normalization -> ReLU steps."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TinyUNet(nn.Module):
    """Compact encoder-decoder with skip connections.

    Input:  (B, 3, H, W)
    Output: (B, 1, H, W) raw foreground logits

    H and W should be divisible by 4 for this two-level educational network.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 1) -> None:
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 16)
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        self.enc2 = DoubleConv(16, 32)
        self.pool2 = nn.MaxPool2d(kernel_size=2)

        self.bottleneck = DoubleConv(32, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(32 + 32, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(16 + 16, 16)

        self.output_conv = nn.Conv2d(16, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input (B,C,H,W), received {tuple(x.shape)}")
        if x.shape[1] != 3:
            raise ValueError(f"Expected 3 image channels, received {x.shape[1]}")
        if x.shape[2] % 4 != 0 or x.shape[3] % 4 != 0:
            raise ValueError("Input height and width must be divisible by 4")

        # Encoder: save high-resolution features for later skip connections.
        enc1 = self.enc1(x)                       # (B,16,H,W)
        enc2 = self.enc2(self.pool1(enc1))        # (B,32,H/2,W/2)
        bottleneck = self.bottleneck(self.pool2(enc2))  # (B,64,H/4,W/4)

        # Decoder: upsample, join matching encoder features, then refine.
        dec2 = self.up2(bottleneck)               # (B,32,H/2,W/2)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.dec2(dec2)                    # (B,32,H/2,W/2)

        dec1 = self.up1(dec2)                     # (B,16,H,W)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.dec1(dec1)                    # (B,16,H,W)

        return self.output_conv(dec1)             # (B,1,H,W), logits
