# Day 02 — Numbers, Vectors, Matrices, and Tensors

**Level:** Beginner to intermediate · **Time:** 2–3 hours  
**Previously studied:** Your earlier first lesson covered numeric representations, embeddings and image tensor layouts. This chapter consolidates that foundation and extends it to shape reasoning.

## 1. Why tensors matter
A neural network does not receive the idea “a cat”; it receives numbers. An image is a grid of pixel values. A text token becomes an integer ID and then an embedding vector. A batch is a collection of examples. These numerical objects are tensors.

## 2. Scalar, vector, matrix, tensor
- Scalar: one value, shape ().
- Vector: one axis, shape (4,).
- Matrix: two axes, shape (2,3).
- Tensor: general N-dimensional array; scalars, vectors and matrices are also tensors.

In shape (2,3,4), there are three axes (rank 3), sizes 2,3,4 and 24 total elements. Rank is not the number of elements.

## 3. Shape is a contract
For an image batch with shape (B,C,H,W):
- B = batch size
- C = channels
- H = height
- W = width

Eight RGB images of size 224×224 have shape (8,3,224,224). Some image libraries use channels-last (B,H,W,C); PyTorch convolution layers conventionally expect channels-first (B,C,H,W). The model interface defines the contract.

## 4. Matrix multiplication
If A has shape (m,n) and B has shape (n,p), A@B is valid and has shape (m,p). Inner dimensions must match.

    A = [[1,2,3],
         [4,5,6]]
    B = [[1,0],
         [0,1],
         [1,1]]
    A @ B = [[4,5],
             [10,11]]

Each output cell is a row-column dot product. For attention, Q @ K transpose produces query-key similarity scores.

## 5. Embeddings as matrices
An embedding table can have shape (vocabulary_size, embedding_dim). For vocabulary 30,000 and embedding width 768, its shape is (30000,768). A sequence of 10 token IDs becomes (10,768), or (B,10,768) when batched.

ViT patch embeddings are structurally similar: each patch is projected into a vector.

## 6. NumPy shape lab
    import numpy as np

    image = np.zeros((224, 224, 3), dtype=np.uint8)  # H,W,C
    batch = np.stack([image] * 8)                    # B,H,W,C
    batch_nchw = np.transpose(batch, (0, 3, 1, 2))
    print(image.shape)      # (224,224,3)
    print(batch.shape)      # (8,224,224,3)
    print(batch_nchw.shape) # (8,3,224,224)

    A = np.array([[1,2,3],[4,5,6]])
    B = np.array([[1,0],[0,1],[1,1]])
    print(A @ B)             # [[4,5],[10,11]]

Transpose permutes axes. Reshape changes grouping while preserving flattened element order. They are not interchangeable.

## 7. PyTorch tensor lab
    import torch

    one_image = torch.randn(3, 224, 224)
    batched = one_image.unsqueeze(0)
    print(batched.shape)  # (1,3,224,224)
    restored = batched.squeeze(0)
    print(restored.shape) # (3,224,224)

Avoid unrestricted squeeze(): if batch size is one, it can accidentally remove the batch axis.

## 8. Broadcasting
Broadcasting allows compatible singleton dimensions to expand logically during operations. A vector (3,) can be added to every row of a matrix (2,3). Compare dimensions from the right; each pair must be equal or one must be 1.

    x = torch.zeros(2, 3)
    bias = torch.tensor([1., 2., 3.])
    print((x + bias).shape)  # (2,3)

## 9. Debugging checklist
1. Print shape, dtype and device at each model boundary.
2. Annotate what every axis means.
3. Verify NCHW versus NHWC.
4. Verify normalized float values versus byte pixels.
5. Check matrix multiplication inner dimensions.
6. Check contiguous memory if a native operator requires it.

## 10. SAM and mobile connection
A typical image path may convert HWC uint8 to resized/normalized NCHW float. The image encoder returns a feature tensor or token representation; prompt encoder and mask decoder have their own contracts. Inspect the exact model and checkpoint—do not guess dimensions from a diagram.

When exporting PyTorch to ONNX/QNN or another runtime, shape, axis order, dtype and static/dynamic dimension behavior must match.

## 11. Exercises with answers
**A:** A=(4,7), B=(7,5). Shape of A@B? **Answer:** (4,5).  
**B:** Single image (3,256,256); add batch axis. **Answer:** (1,3,256,256).  
**C:** Why is reshape not a replacement for permute when changing HWC to CHW? **Answer:** Reshape preserves flattened element order; permute changes axis order.

## 12. Interview questions
1. Tensor rank? Number of axes.
2. Matrix multiplication condition? Inner dimensions match.
3. What does transpose do? Permutes axes.
4. What is broadcasting? Compatible singleton dimensions expand logically.
5. Why does layout matter? Kernels and exported interfaces expect a particular axis order.
6. Why avoid blind squeeze? It may remove batch dimension.
7. What is an embedding tensor? A collection of learned dense vectors.

## Revision sheet
Image libraries often use HWC; PyTorch commonly uses NCHW. Text embeddings often use (B,sequence_length,embedding_dim). Matrix product: (m,n)@(n,p)->(m,p). Always inspect shape, dtype and device.

## Next lesson
Day 03 develops linear algebra operations and explains how matrix multiplication becomes a learned transformation inside a neural network.


## 13. Coding ladder: from one number to image tensors

The goal is to become comfortable inspecting shapes before using big models.

### Step A — One value, one variable

    pixel_brightness = 180
    print(pixel_brightness)
    print(type(pixel_brightness))

A variable is a named place to keep a value. type tells you what kind of value Python sees.

### Step B — A list of pixel values

    pixels = [12, 80, 120, 255]
    print(pixels[0])      # first item; Python starts counting at zero
    print(len(pixels))    # number of items

### Step C — A NumPy array

    import numpy as np
    pixels = np.array([12, 80, 120, 255], dtype=np.uint8)
    print(pixels.shape)   # (4,)
    print(pixels.dtype)   # uint8

### Step D — Turn it into a tiny grayscale image

    image = np.array([
        [0, 50, 100],
        [150, 200, 255]
    ], dtype=np.uint8)
    print(image.shape)  # (2,3): 2 rows, 3 columns
    print(image[0, 1])  # 50: row 0, column 1

### Step E — Turn it into a batch

    batch = np.stack([image, image])
    print(batch.shape)   # (2,2,3): batch, height, width

### Step F — Practice reading shapes
Write down the meaning of every axis before running these:
- (1,3,224,224) — one RGB image, channels first.
- (8,3,224,224) — eight RGB images.
- (2,196,768) — batch of 2 sequences, 196 tokens each, each token 768 values wide.

**Independent task:** Create a 3×4 array with numbers 0 through 11, print its shape, select the second row, and select the third column. Then stack two copies into a batch.

**Check yourself:** If the output says (2,3,4), there are 2 groups, each with 3 rows and 4 columns. Total elements = 2×3×4 = 24.


---

# Day 2 — Classroom expansion: see the numbers behind images

## 14. Visual guide

Use these diagrams while revising. Try to redraw each one from memory.

### 14.1 Scalar, vector, matrix and tensor

![Scalar vector matrix tensor dimensions](images/tensor-dimensions.svg)

A scalar has one value, a vector has one axis, a matrix has two axes, and a tensor can have any number of axes. Scalars, vectors and matrices are all tensors.

### 14.2 A grayscale image is a matrix

![Grayscale pixel values in a 2 by 3 image](images/grayscale-image-grid.svg)

The six pixel values form two rows and three columns. The top-left pixel is at row 0, column 0. The bottom-right pixel is at row 1, column 2.

### 14.3 HWC versus CHW

![HWC and CHW layouts](images/hwc-chw-layout.svg)

The values describe the same RGB image, but the axes are ordered differently. Use transpose/permute to reorder axes. Do not use reshape as a substitute.

### 14.4 Batch dimension

![Eight images combined into a batch tensor](images/batch-dimension.svg)

A batch of eight RGB images, each 224 by 224, has shape (8,3,224,224) in channels-first format. The first dimension is the batch size.

## 15. A complete NumPy shape lab

Run this entire program in one Python file or notebook cell.

    import numpy as np

    # A tiny grayscale image: 2 rows and 3 columns
    gray = np.array([
        [0, 50, 100],
        [150, 200, 255]
    ], dtype=np.uint8)

    print("Grayscale image:")
    print(gray)
    print("Shape:", gray.shape)
    print("Data type:", gray.dtype)
    print("Pixel at row 1, column 2:", gray[1, 2])

    # Create an RGB image with height=2, width=3, channels=3
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb[0, 0] = [255, 0, 0]   # red pixel
    rgb[0, 1] = [0, 255, 0]   # green pixel
    rgb[0, 2] = [0, 0, 255]   # blue pixel

    print("RGB HWC shape:", rgb.shape)
    print("First pixel RGB:", rgb[0, 0])

    # Change HWC to CHW
    chw = np.transpose(rgb, (2, 0, 1))
    print("RGB CHW shape:", chw.shape)

    # Add a batch dimension: two copies of this image
    batch = np.stack([chw, chw], axis=0)
    print("Batch shape:", batch.shape)

Expected shapes:
- grayscale: (2,3)
- RGB HWC: (2,3,3)
- RGB CHW: (3,2,3)
- two-image batch: (2,3,2,3)

Expected first RGB pixel: [255, 0, 0].

Understand the indexing: rgb[0,0] selects the first row and first column, leaving the channel axis. It returns the three channel values for that pixel.

## 16. PyTorch: create and inspect a tensor

NumPy is useful for array manipulation. PyTorch provides tensors and operations used to build and run neural networks.

    import torch

    # One RGB image: C, H, W
    image = torch.zeros((3, 224, 224), dtype=torch.float32)
    print(image.shape)
    print(image.dtype)

    # Add a batch axis
    batch = image.unsqueeze(0)
    print(batch.shape)

    # Remove only the batch axis we just added
    image_again = batch.squeeze(0)
    print(image_again.shape)

Expected shapes:
- image: torch.Size([3, 224, 224])
- batch: torch.Size([1, 3, 224, 224])
- image_again: torch.Size([3, 224, 224])

**Why specify squeeze(0)?** It removes axis 0 only. A blind squeeze() removes every axis whose size is 1. That can accidentally remove a batch dimension when batch size is one.

## 17. Shape reasoning — solve before running

For every shape, state what each axis represents and calculate the total number of elements.

1. (5,)
2. (4,6)
3. (2,3,4)
4. (1,3,224,224)
5. (8,3,224,224)
6. (2,196,768)

### Answers with reasoning

1. (5,) — one axis of length 5; total 5.
2. (4,6) — 4 rows and 6 columns; total 24.
3. (2,3,4) — 2 groups, 3 rows per group, 4 values per row; total 24.
4. (1,3,224,224) — one RGB image, channels first; total 150,528.
5. (8,3,224,224) — eight RGB images; total 1,204,224.
6. (2,196,768) — batch of 2 sequences, 196 tokens each, 768 values per token; total 301,056.

For shape (2,196,768), the dimensions are not image height and width. The meaning of an axis depends on the data and model contract.

## 18. Common mistakes to watch for

- Confusing rank with element count. Rank is the number of axes. Shape (2,3,4) has rank 3 and 24 elements.
- Assuming every image uses the same layout. Check the library and model contract.
- Using reshape to change HWC to CHW. Use transpose/permute.
- Forgetting the batch axis. A model may expect (B,C,H,W), even when B=1.
- Assuming uint8 and float32 are interchangeable. Check the model's required dtype and normalization.
- Using unrestricted squeeze and accidentally removing an axis you need.

## 19. Day 2 coding assignment — write it without copying

Create a file named day2_image_lab.py and complete these tasks in order:

1. Create a scalar variable and print its type.
2. Create a Python list with six pixel values.
3. Convert the list into a NumPy array with dtype uint8.
4. Create the 2×3 grayscale image from Section 15.
5. Print its shape, dtype, first pixel and last pixel.
6. Create a 2×3 RGB image and set one pixel to red.
7. Convert HWC to CHW using transpose.
8. Stack two images into a batch.
9. Print and explain the shape after every transformation.
10. In comments, explain what every axis means.

**Extra challenge:** Write a function inspect_image(array) that prints its shape, dtype, number of dimensions (ndim) and total element count (size). Test it with the grayscale image, RGB image and batch.

Hint: NumPy arrays provide .shape, .dtype, .ndim and .size.

## 20. Interview questions

**What is a tensor?** A multi-dimensional numerical array. Scalar, vector and matrix are special cases.

**What is tensor rank?** The number of dimensions/axes.

**What is the shape of an RGB image?** It depends on layout. HWC might be (H,W,3); CHW might be (3,H,W).

**What is NCHW?** Batch, channels, height and width.

**Why do we add a batch dimension?** Many model interfaces process a collection of examples and expect a batch axis, even when it contains one image.

**What is the difference between reshape and transpose?** Reshape changes grouping; transpose reorders axes.

**Why convert image data to float32?** Neural-network operations commonly use floating-point values, but the exact required dtype and normalization depend on the model.

## 21. Completion checklist

You are ready for Day 3 when you can:
- explain scalar, vector, matrix and tensor;
- read a shape and describe each axis;
- create a grayscale image using NumPy;
- explain RGB channels;
- convert HWC to CHW with transpose;
- create a batch and identify its batch axis;
- explain why dtype and layout matter at inference time;
- complete the coding assignment without copying the examples.

## 22. Preview of Day 3

Tomorrow we move from storing numbers to performing calculations with them. We will study vectors, dot products, matrix multiplication and why neural networks use these operations to transform input features. This is the mathematical foundation for embeddings and attention later in the course.
