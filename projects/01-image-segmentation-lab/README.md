# Project 01 — Build an Image Segmentation System From Zero

**Difficulty:** Beginner → Intermediate → Advanced  
**Tools:** Python, NumPy, PyTorch, Matplotlib, optional ONNX

This is the practical companion to the 60-day AI/ML course. You will start with simple Python arrays, create images and correct masks, build a neural network, train it, evaluate it, inspect its mistakes and export it.

> **Important:** This project trains a small U-Net-style model on generated geometric shapes. It is an educational project for understanding segmentation and the engineering workflow. It is not SAM, not a production-quality segmentation model, and not a substitute for evaluating your actual Samsung/SAM checkpoint.

## 1. What are we building?

Imagine a photo with a bright circle on a dark background. We want a program to color the circle's pixels as foreground and everything else as background.

The computer does not understand the word “circle”. It sees numbers. Our program creates:
- an input image: a grid of pixel numbers;
- a target mask: another grid where 1 means foreground and 0 means background;
- a neural network: a function that learns to turn the image into a mask.

By finishing the project, you will learn Python functions/classes, NumPy arrays, tensor shapes, image channels, a U-Net-style network, loss functions, a training loop, backpropagation, IoU, Dice, prediction visualization and ONNX export.

## 2. The complete data flow

    Random shape settings
            |
            v
    Python creates an RGB image
            |
            +------> Correct mask (ground truth)
            |
            v
    Image becomes a float tensor
            |
            v
    Segmentation model (small U-Net)
            |
            v
    Predicted mask logits
            |
            v
    Loss compares prediction with correct mask
            |
            v
    Backpropagation calculates gradients
            |
            v
    Optimizer updates model weights
            |
            +---------- repeat for many batches

At prediction time, we do not calculate loss or update weights. We only run the trained model and turn its output into a mask.

## 3. Project files

    01-image-segmentation-lab/
        README.md
        requirements.txt
        src/
            __init__.py
            data.py
            model.py
            train.py
            evaluate.py
            predict.py
            export_onnx.py
            check_model.py
        artifacts/
        outputs/

The artifacts folder will hold the trained model. The outputs folder will hold charts or predicted masks. Both can be empty at the beginning.

## 4. Set up Python

Use Python 3.10 or newer if possible. From inside this project folder:

    python -m venv .venv

Activate it:

**Windows PowerShell**
    .venv\Scripts\Activate.ps1

**macOS/Linux**
    source .venv/bin/activate

Install dependencies:

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

If you want GPU acceleration, select the correct PyTorch installation for your operating system and GPU from the official PyTorch installation page. A CPU-only setup is fine for the first run; it may train more slowly.

---

# Part A — Understand the data before the model

## 5. First build a mask by hand

A mask is an image-like grid. In this example, 1 means foreground and 0 means background:

    mask = [
        [0, 0, 0, 0],
        [0, 1, 1, 0],
        [0, 1, 1, 0],
        [0, 0, 0, 0],
    ]

The four 1s represent the object.

**Do this without a library first:**
1. Create the nested list.
2. Print every row.
3. Count how many foreground pixels there are.
4. Change one background value to 1 and count again.

Expected foreground count at the beginning is 4.

A model's output is not initially a pretty transparent overlay. It is a grid of numbers. Understanding those numbers is the foundation of segmentation.

## 6. Understand tensor shapes

A color image with height 128, width 128 and 3 channels may be stored by NumPy as:

    (128, 128, 3)  # Height, Width, Channels

PyTorch convolution models commonly use:

    (Batch, Channels, Height, Width)
    (1, 3, 128, 128)

A mask for one image will be:

    (1, 1, 128, 128)

The first 1 is the batch size, the second 1 is the mask channel, and the final two values are height and width. A shape is a contract. If a model expects channels-first but receives channels-last, axes mean different things even if the total number of values is unchanged.

---

# Part B — Generate your own labelled images

## 7. Why generate data instead of downloading it?

For a first project, downloading a large dataset creates extra problems: file formats, annotations, storage and preprocessing. We generate circles and squares ourselves. Since our program creates each shape, it also knows the exact correct mask.

Open **src/data.py**. A PyTorch Dataset is an object that answers: “For item number i, give me its input and correct answer.”

Our dataset returns:
- image tensor with shape (3,H,W);
- mask tensor with shape (1,H,W).

The DataLoader will later collect several examples into a batch.

Read the implementation in this order:
1. The constructor stores the number of examples and image size.
2. The length method tells PyTorch how many examples exist.
3. The item method creates one image/mask pair.
4. A coordinate grid gives every pixel an x and y position.
5. The circle rule selects points satisfying (x-cx)² + (y-cy)² ≤ r².
6. The square rule selects points inside its horizontal and vertical boundaries.
7. The mask becomes float values; the image changes from HWC to CHW.

### Your first modification

Add an ellipse. Its inside-pixel rule is:

    ((x - center_x) / radius_x) ** 2
    + ((y - center_y) / radius_y) ** 2 <= 1

Try making the ellipse wide and then tall. The mask must change with the generated image.

### Checkpoint A

Run:

    python -m src.check_model

You should see image and mask shapes, followed by a model output shape. If it fails, read the shape or import error before moving forward.

---

# Part C — Build the neural network

## 8. What is a segmentation network?

We use a small U-Net-style model. U-Net is an encoder-decoder design often used for image segmentation.

- Encoder: reduces image width and height while learning useful features.
- Bottleneck: processes a compact, high-level representation.
- Decoder: increases the representation back toward the original image size.
- Skip connection: sends earlier detail-rich features to the decoder so small boundaries are easier to recover.

    Image
      |
    Encoder 1 -----------+
      |                  |
    Downsample           |
      |                  |
    Encoder 2 ------+    |
      |             |    |
    Downsample      |    |
      |             |    |
    Bottleneck      |    |
      |             |    |
    Upsample        |    |
      +--- Join ----+    |
            |            |
         Decoder         |
            |            |
         Upsample        |
            +--- Join ---+
                 |
              Decoder
                 |
          One-channel logits

A skip connection is like keeping a copy of important detail from an earlier step so the decoder can use it later.

## 9. Understand each building block

Open **src/model.py**.

**Convolution:** a small learnable filter moves over the image and combines nearby pixel/feature values. It can learn patterns such as edges and corners.

**ReLU:** turns negative values into zero and keeps positive values. This non-linearity helps a network learn more than one simple linear transformation.

**Max pooling:** reduces spatial dimensions by keeping a strong value from each small region.

**Transposed convolution:** learns to increase spatial size in the decoder.

**Concatenation:** joins feature channels from encoder and decoder. Their height and width must match.

**Output convolution:** creates one foreground score for each pixel.

### Why does the model output logits?

The final layer returns raw scores called logits. They can be negative or positive. Sigmoid converts each score into a value between 0 and 1. During training, BCEWithLogitsLoss expects raw logits because it combines sigmoid and binary cross entropy in a numerically stable calculation.

### Shape exercise

For a 128×128 input, print the shape after each encoder, pooling, upsampling and concatenation. Do not guess. Explain why the final output has one channel and the same height/width as the target mask.

---

# Part D — Train the model

## 10. What does training mean?

At the start, network weights are random, so the first prediction will be poor.

For each batch:
1. The model receives images.
2. It predicts mask logits.
3. Loss compares predictions with the correct masks.
4. Backpropagation calculates how each weight contributed to the loss.
5. The optimizer adjusts weights a little.
6. The process repeats for many batches.

One pass through the full training dataset is called an **epoch**.

## 11. Understand the loss

We combine two ideas.

**Binary cross entropy (BCE)** checks each pixel's predicted foreground/background score against its correct label.

**Dice loss** focuses on overlap between the predicted foreground and correct foreground. This is useful when background pixels greatly outnumber foreground pixels.

    Dice = (2 * intersection + epsilon)
           / (predicted_pixels + target_pixels + epsilon)

    Dice loss = 1 - Dice

Epsilon is a tiny number that prevents division by zero.

The code uses:

    total_loss = BCE_loss + Dice_loss

## 12. Read the training loop slowly

Open **src/train.py** and follow this sequence:

    model.train()
    optimizer.zero_grad()
    logits = model(images)
    loss = criterion(logits, masks)
    loss.backward()
    optimizer.step()

- model.train() enables training behavior for layers such as BatchNorm.
- zero_grad() clears old gradients.
- model(images) runs the forward pass.
- criterion(...) measures error.
- backward() calculates gradients.
- step() updates weights.

If you forget zero_grad(), gradients accumulate between batches. If you forget step(), weights are not updated.

## 13. Run the first training session

Start small:

    python -m src.train --epochs 3 --train-samples 160 --val-samples 40

After that works, try:

    python -m src.train --epochs 10 --train-samples 800 --val-samples 160

Training speed depends on CPU/GPU. Reduce sample count, image size or batch size on a slower computer. The script automatically selects CUDA when available, otherwise CPU.

The best checkpoint is saved to **artifacts/best_model.pt**.

### What should you observe?

- Training loss should generally move down.
- Validation loss should improve at first, though it may fluctuate.
- Falling training loss with rising validation loss can indicate overfitting.
- NaN or extremely high loss requires debugging, not simply more epochs.

---

# Part E — Measure model quality

## 14. Why loss alone is not enough

Loss is the number used to train the model. A product team also needs understandable measures of mask quality.

For a binary mask:
- True positive (TP): predicted foreground and actually foreground.
- False positive (FP): predicted foreground but actually background.
- False negative (FN): missed foreground pixel.

    IoU  = TP / (TP + FP + FN)
    Dice = 2*TP / (2*TP + FP + FN)

Both range from 0 to 1 for ordinary non-empty comparisons; larger is better. They measure overlap, not runtime speed.

Run:

    python -m src.evaluate --checkpoint artifacts/best_model.pt

The evaluation code converts logits into binary predictions using a threshold, counts TP/FP/FN and calculates metrics.

### Exercise

Change the threshold from 0.5 to 0.3 and then 0.7. A lower threshold usually predicts more foreground; a higher threshold usually predicts less. The best threshold depends on the model and the task.

---

# Part F — Inspect predictions visually

## 15. Never trust only one metric

Two models may have similar Dice scores but different errors. Inspect actual examples.

Run:

    python -m src.predict --checkpoint artifacts/best_model.pt --index 3

The figure displays:
1. Input image.
2. Correct mask.
3. Predicted mask.

Try indices 1, 5 and 15. Look for missed parts, background incorrectly selected, jagged boundaries and shifted masks.

---

# Part G — Export and connect to mobile

## 16. What does exporting mean?

PyTorch is convenient for experiments. A mobile app may use a different runtime. Exporting creates a representation another tool/runtime can consume.

Optional ONNX export (install the extra packages first):

    python -m pip install -r requirements-onnx.txt
    python -m src.export_onnx --checkpoint artifacts/best_model.pt

It writes **artifacts/segmentation_model.onnx**.

An exported file is not automatically guaranteed to work on every runtime. Verify input/output names, shape, layout, dtype, numerical similarity against PyTorch, operator support, latency and memory.

## 17. Connect this to Android, C++ and SAM

The toy model accepts a tensor shaped (B,3,128,128) and returns logits shaped (B,1,128,128). Your real SAM model has different components, shapes and preprocessing. Never copy toy dimensions into production integration.

A mobile application often follows this pattern:

    Android/Kotlin
       |
       | image + user prompt
       v
    preprocessing
       |
       v
    native inference interface (C++ / JNI)
       |
       v
    model runtime (CPU / GPU / NPU)
       |
       v
    output post-processing
       |
       v
    Kotlin/UI displays mask overlay

For SAM, also understand:
- Image encoder creates image features.
- Prompt encoder converts points/boxes/masks into prompt features.
- Mask decoder combines prompt and image features.
- Image embedding cache avoids recomputing image features for every prompt on the same image.
- Prompt coordinates must match the resized/padded image.
- Predicted masks must be mapped back to original image coordinates.

The toy project teaches the image-to-mask learning loop. SAM adds prompt conditioning and a more sophisticated architecture.

## 18. Write the model contract

Create **model_contract.md** and record:
- input shape;
- input dtype;
- expected pixel range;
- channel order;
- resize policy;
- output shape;
- whether output is logits or probabilities;
- threshold used for visualization.

Do this for the toy model. Later repeat it for your real SAM checkpoint and exported model.

---

# Part H — Exercises from beginner to independent developer

## Level 1 — Understand
1. What is an image?
2. What is a segmentation mask?
3. Why does the model output one channel?
4. What is the difference between logits and a binary mask?

## Level 2 — Modify
1. Change image size from 128 to 96 and verify that downsampling/upsampling still align.
2. Generate ellipses in addition to circles and squares.
3. Change the number of training samples.
4. Change threshold and compare predictions.

## Level 3 — Implement
1. Write IoU from two binary arrays.
2. Write Dice score without a library metric.
3. Add a command-line argument for random seed.
4. Save one prediction figure automatically.

## Level 4 — Debug
1. Change mask shape accidentally and observe the training error.
2. Change image channel order and explain the shape.
3. Remove optimizer.zero_grad() and explain gradient accumulation.
4. Apply sigmoid before BCEWithLogitsLoss and explain why that is incorrect for this loss.

## Level 5 — Extend
1. Add a second object to each generated image and update the mask.
2. Add random backgrounds and more noise.
3. Add a train/validation loss plot.
4. Compare BCE-only training against BCE + Dice training.

## Level 6 — Transfer learning to SAM
Draw the SAM component diagram and list the input/output contract at each component. Identify which stages can be cached and which run again after a new prompt.

---

# Part I — Explain your work like an engineer

You have completed the project when you can answer without reading the code:
1. How is one synthetic training example generated?
2. Why does the dataset return image and mask?
3. Why convert HWC to CHW?
4. What do encoder and decoder do?
5. Why are skip connections useful?
6. What is a logit?
7. What is the difference between BCE and Dice loss?
8. What happens in backward()?
9. What does the optimizer update?
10. How is IoU calculated?
11. Why inspect predictions visually?
12. Why does ONNX export not guarantee compatibility with every mobile accelerator?

## Final deliverable

Keep a working training run, a prediction image, your model contract, answers to the 12 questions and one extension you implemented yourself. Do not commit large checkpoint files unless you intend to store model binaries in Git.

This is evidence that you can build and explain a complete ML pipeline—not just repeat definitions.
