# Model Contract — TinyUNet Educational Segmentation Model

This contract describes the toy model in this project. It does **not** describe SAM or a production Gallery model.

## Input

| Property | Contract |
|---|---|
| Tensor name | image |
| Shape | (B, 3, H, W) |
| Layout | NCHW: batch, channels, height, width |
| Data type | float32 |
| Value range | [0.0, 1.0] |
| Channels | RGB |
| Spatial size | H and W divisible by 4; default 128×128 |
| Preprocessing | Synthetic generator already creates RGB values in [0,1] and converts HWC to CHW |

## Output

| Property | Contract |
|---|---|
| Tensor name | mask_logits |
| Shape | (B, 1, H, W) |
| Data type | float32 |
| Meaning | Raw foreground logits; not yet a binary mask |

## Post-processing

1. Apply sigmoid to logits to produce values between 0 and 1.
2. Apply a threshold (default 0.5) to create a binary foreground mask.
3. For a real image pipeline, resize/map the mask back to original image coordinates using the same geometry used during preprocessing.

## Questions to answer when replacing the toy model with SAM

- Does the image encoder take a fixed input size?
- Does preprocessing resize, pad or both?
- What is the exact RGB/BGR convention and normalization?
- What are the image embedding dimensions and dtype?
- How are point and box coordinates scaled?
- Does the mask decoder return logits, probabilities or already post-processed masks?
- Which outputs are required by the application?
- Can image embeddings be cached for repeated prompts?
- Which runtime executes each graph on the target phone?
