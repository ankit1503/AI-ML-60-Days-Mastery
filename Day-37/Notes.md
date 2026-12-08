# Day 37 — Segment Anything Model (SAM): Architecture Overview

**Previously studied:** You reached the SAM architecture chapter in your earlier course. This expanded reference organizes the components and connects them to mobile inference.

## 1. What problem does SAM solve?
Traditional segmentation systems are often trained for a fixed set of categories. SAM is designed for promptable segmentation: a user supplies a prompt (point, box or mask), and the model predicts one or more masks for the prompted region.

A prompt is not necessarily a class label. A point can mean “segment the object at this location” without naming the object category.

## 2. Three major components

    Input image
        |
    Image Encoder
        |
    Image Embedding (can be cached)
        |
    Prompt Encoder  <--- point / box / mask prompt
        |
    Prompt Embeddings
        |
    Mask Decoder
       /       \
    Mask logits  Quality score

**Image encoder:** transforms the image into a feature representation. Original SAM uses a large Vision Transformer-based image encoder.

**Prompt encoder:** converts sparse prompts (points/boxes) and dense prompts (mask inputs) into embeddings that interact with image features.

**Mask decoder:** combines image and prompt information and predicts candidate mask logits and quality estimates.

## 3. Why cache image embeddings?
Image encoding is typically the expensive part. If a user clicks several points on the same image, compute the image embedding once and reuse it while running prompt encoding and mask decoding for each interaction. Invalidate the cache when the source image or relevant preprocessing changes.

## 4. Logits are not yet a final binary mask
The decoder commonly emits mask logits: real-valued scores before thresholding. A probability-like score can be obtained through sigmoid for binary interpretation, then thresholded according to the implementation.

    mask logits -> sigmoid/probability (if needed) -> threshold -> binary mask

Do not apply sigmoid twice. Some APIs return logits; others expose post-processed masks. Inspect the exact API and checkpoint implementation.

## 5. Quality score and multiple masks
SAM can return multiple candidate masks for ambiguous prompts. A predicted quality/IoU score helps rank candidates. It is a model estimate, not a guarantee of actual IoU against ground truth.

## 6. Mobile deployment interface
A practical Android flow:
1. Kotlin receives an image and user interaction.
2. Preprocessing resizes/pads the image and normalizes channels as required.
3. C++ or a runtime wrapper executes the image encoder.
4. Image embedding is retained for subsequent prompts.
5. Prompt coordinates are transformed consistently with image resizing/padding.
6. Prompt encoder and mask decoder run.
7. Output logits are post-processed and mapped back to original image coordinates.
8. Kotlin/UI renders the mask overlay.

The contract between stages must specify shape, dtype, layout, coordinate system, normalization, memory ownership and error behavior. A mismatch in prompt coordinate scaling can make a correct model appear inaccurate.

## 7. Evaluation and product metrics
- IoU: intersection area divided by union area.
- Dice: twice the intersection divided by the sum of predicted and ground-truth foreground sizes.
- Latency: measure each stage and end-to-end.
- Memory: peak runtime memory, model weights and cached embeddings.
- Robustness: behavior across image sizes, lighting, object scales and prompt locations.

Measure image encoder latency separately from prompt-to-mask latency. Interactive responsiveness depends heavily on the repeated prompt path.

## 8. Interview questions
1. Three main components? Image encoder, prompt encoder and mask decoder.
2. Why cache image embeddings? Reuse expensive image features across prompts on one image.
3. What is a mask logit? An unthresholded real-valued mask score.
4. Why multiple masks? Some prompts are ambiguous and have multiple plausible regions.
5. What does quality score mean? A learned estimate of mask quality, often related to IoU.
6. Why are prompt coordinate transforms critical? Prompts must align with the transformed image coordinate system.
7. What should be measured on device? Stage latency, peak memory, model size, quality and thermal/power behavior.

## 9. Practical investigation task
In the exact SAM code/checkpoint used by your project, locate:
- image preprocessing and resize/pad logic;
- image encoder input and output shapes;
- prompt encoder point/box coordinate conventions;
- mask decoder outputs and whether they are logits;
- post-processing back to original image size;
- embedding cache lifecycle.

Record observed shapes and dtypes. Do not substitute guessed shapes from another SAM variant.

## Next lesson
Day 38 dives into the image encoder and its feature tensor. Trace the actual implementation rather than treating SAM as a black box.
