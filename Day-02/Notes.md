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
