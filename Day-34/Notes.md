# Day 34 — Vision Transformer: Patches, Embeddings, and Spatial Tokens

**Previously studied:** You have studied ViT foundations and patch embedding. This chapter expands the image-to-token path with concrete shape calculations.

## 1. Why use a Transformer for images?
A CNN builds spatial features through local convolutions. A Vision Transformer converts image regions into tokens and uses attention to exchange information across positions. The model can learn long-range relationships, while positional information supplies spatial location.

## 2. Patchification
For image H×W and square patch P×P, assuming divisibility:

    N = (H/P) * (W/P)

For 224×224 with patch size 16, there are 14×14=196 patches. An RGB patch contains 16×16×3=768 values before projection.

## 3. Patch embedding with Conv2d
A convolution with kernel size P and stride P is a convenient implementation of non-overlapping patch projection.

    import torch
    import torch.nn as nn

    patch_projection = nn.Conv2d(3, 64, kernel_size=16, stride=16)
    image = torch.randn(1, 3, 224, 224)
    feature_map = patch_projection(image)       # (1,64,14,14)
    tokens = feature_map.flatten(2).transpose(1, 2)
    print(tokens.shape)                          # (1,196,64)

The convolution performs a learned projection for every patch. The flatten/transpose converts the 2D feature grid into a token sequence.

## 4. Position and class tokens
Positional embeddings identify spatial patch locations. Some classification ViTs add a learnable class token that aggregates information for image-level prediction. Dense prediction systems often preserve spatial patch tokens and may use specialized decoders rather than relying only on a class token.

## 5. Patch-size trade-off
Smaller patches create more tokens and finer spatial granularity. But attention cost grows quadratically with token count. For a fixed image, halving patch width in both dimensions creates four times as many tokens and about sixteen times as many pairwise attention scores.

## 6. Connection to SAM
The original SAM image encoder is ViT-based and produces image features used by the prompt encoder/mask decoder pathway. Do not assume its internal dimensions equal a small educational ViT example. Inspect the exact checkpoint/configuration and trace actual tensor shapes in code.

## 7. Interview questions
1. How many patches for 224×224 with P=16? 196.
2. Why use Conv2d for patch embedding? Kernel and stride equal patch size perform learned non-overlapping patch projection.
3. What does flatten(2) do? Flattens spatial dimensions while preserving batch and channel axes.
4. Why transpose after flatten? Convert channel-first feature maps to token-major sequence layout.
5. Smaller patch trade-off? Better spatial granularity but more tokens and much higher attention cost.
6. What is a class token? A learned token used by some ViTs for global image representation.

## Practice
For 384×384 image and patch size 16, calculate token count: 24×24=576. Attention matrix per head has 576×576=331,776 scores.

## Next lesson
Day 35 studies attention maps and how to inspect token-to-token information routing.
