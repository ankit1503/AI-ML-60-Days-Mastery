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


---

# 23. Assignment solutions — Day 2

Try the assignment yourself first. Then use these worked answers to compare your approach. The aim is to understand why each line is present, not just copy the final program.

## 23.1 Complete solution: day2_image_lab.py

    import numpy as np

    # Task 1: A scalar is one single value.
    pixel_brightness = 180
    print("Scalar:", pixel_brightness)
    print("Scalar type:", type(pixel_brightness))

    # Task 2: A Python list containing six pixel values.
    pixel_values = [0, 50, 100, 150, 200, 255]
    print("Python list:", pixel_values)

    # Task 3: Convert the list to a NumPy array of unsigned 8-bit integers.
    pixels_array = np.array(pixel_values, dtype=np.uint8)
    print("NumPy array:", pixels_array)
    print("Array dtype:", pixels_array.dtype)
    print("Array shape:", pixels_array.shape)

    # Task 4: Create a 2-row by 3-column grayscale image.
    gray_image = np.array([
        [0, 50, 100],
        [150, 200, 255]
    ], dtype=np.uint8)

    # Task 5: Inspect shape, dtype, first pixel and last pixel.
    print("\nGrayscale image:")
    print(gray_image)
    print("Shape:", gray_image.shape)
    print("Dtype:", gray_image.dtype)
    print("First pixel:", gray_image[0, 0])
    print("Last pixel:", gray_image[1, 2])

    # Task 6: Create a 2x3 RGB image in HWC layout.
    # Axis 0 = height, axis 1 = width, axis 2 = RGB channels.
    rgb_image = np.zeros((2, 3, 3), dtype=np.uint8)

    # Set the pixel at row 0, column 0 to pure red.
    rgb_image[0, 0] = [255, 0, 0]

    print("\nRGB image shape (HWC):", rgb_image.shape)
    print("Red pixel:", rgb_image[0, 0])

    # Task 7: Reorder axes from HWC to CHW.
    # New axis 0 = channels, axis 1 = height, axis 2 = width.
    chw_image = np.transpose(rgb_image, (2, 0, 1))
    print("RGB image shape (CHW):", chw_image.shape)

    # Task 8: Stack two copies along a new first axis (batch axis).
    # Batch axis 0 = image number.
    image_batch = np.stack([chw_image, chw_image], axis=0)
    print("Batch shape (NCHW):", image_batch.shape)

    # Task 9 and 10: A helper to explain the structure of an array.
    def inspect_image(array, name):
        print("\nInspecting:", name)
        print("Shape:", array.shape)
        print("Dtype:", array.dtype)
        print("Number of dimensions:", array.ndim)
        print("Total elements:", array.size)

    inspect_image(gray_image, "grayscale image")
    inspect_image(rgb_image, "RGB HWC image")
    inspect_image(image_batch, "two-image NCHW batch")

## 23.2 Expected output

The exact formatting of NumPy's type name can vary slightly by version, but the values and shapes should match.

    Scalar: 180
    Scalar type: <class 'int'>
    Python list: [0, 50, 100, 150, 200, 255]
    NumPy array: [  0  50 100 150 200 255]
    Array dtype: uint8
    Array shape: (6,)

    Grayscale image:
    [[  0  50 100]
     [150 200 255]]
    Shape: (2, 3)
    Dtype: uint8
    First pixel: 0
    Last pixel: 255

    RGB image shape (HWC): (2, 3, 3)
    Red pixel: [255   0   0]
    RGB image shape (CHW): (3, 2, 3)
    Batch shape (NCHW): (2, 3, 2, 3)

    Inspecting: grayscale image
    Shape: (2, 3)
    Dtype: uint8
    Number of dimensions: 2
    Total elements: 6

    Inspecting: RGB HWC image
    Shape: (2, 3, 3)
    Dtype: uint8
    Number of dimensions: 3
    Total elements: 18

    Inspecting: two-image NCHW batch
    Shape: (2, 3, 2, 3)
    Dtype: uint8
    Number of dimensions: 4
    Total elements: 36

## 23.3 Explanation of the important lines

- np.array(..., dtype=np.uint8) creates a NumPy array and stores each value as an unsigned 8-bit integer.
- gray_image.shape is (2,3): two rows and three columns.
- gray_image[0,0] selects the top-left pixel. Python indexes start at zero.
- rgb_image has shape (2,3,3): two rows, three columns, and three colour channels.
- rgb_image[0,0] returns the three channel values for the first pixel: red, green and blue.
- np.transpose(rgb_image, (2,0,1)) changes the axis order from HWC to CHW.
- np.stack([...], axis=0) creates a new first dimension containing the two images.
- array.ndim reports the number of axes.
- array.size reports the total number of stored elements, which is the product of all dimensions.

## 23.4 How to calculate the expected shapes yourself

For the RGB image:
- HWC = (2,3,3)
- Total elements = 2 × 3 × 3 = 18

After transpose:
- CHW = (3,2,3)
- Total elements remain 3 × 2 × 3 = 18. Transpose changes axis order, not the number of values.

After stacking two copies:
- NCHW = (2,3,2,3)
- Total elements = 2 × 3 × 2 × 3 = 36

The batch contains two images, so the number of elements doubles from 18 to 36.

## 23.5 Common errors and how to fix them

**Error: ModuleNotFoundError: No module named 'numpy'**

Install NumPy in the Python environment you are using:

    python -m pip install numpy

**Error: IndexError when reading a pixel**

Check that the row and column indices exist. For a shape (2,3), valid row indices are 0 and 1; valid column indices are 0, 1 and 2.

**Unexpected shape after transpose**

Print the original shape first. For HWC, use np.transpose(image, (2,0,1)). The axis order tuple says which original axis becomes each new axis.

**RGB values look like separate rows after conversion**

That is expected in CHW layout: the first axis now selects the colour channel. For example, chw_image[0] is the red-channel 2D image.

## 23.6 What you should be able to explain after the solution

1. Why does the RGB image have 18 elements? Because 2 × 3 × 3 = 18.
2. Why does transpose preserve 18 elements? It only reorders the axes.
3. Why does the batch have 36 elements? It contains two copies of an 18-element image.
4. Why is the batch shape (2,3,2,3)? Batch size 2, channels 3, height 2, width 3.
5. What does the red pixel [255,0,0] mean? Maximum red, zero green and zero blue.

**Learning rule:** First try to write the code from memory. Then compare it with this solution. If your output differs, identify the first line where your result diverges and inspect the shape and dtype there.


---

# 24. Complete function guide — NumPy and PyTorch

This section explains the Python, NumPy and PyTorch functions used in Day 2. Do not memorise names. Understand what problem each function solves, what goes into it, and what comes out.

## 24.1 First understand function calls versus attributes

Look at these examples:

    np.array([1, 2, 3])
    image.shape
    image.dtype

- `np.array(...)` is a function call. Parentheses mean we are asking Python to perform an operation.
- `.shape` is an attribute. It gives information about an existing array; it is not called with parentheses.
- `.dtype` is also an attribute. It tells us the data type used to store values.

This distinction is useful when reading Python code. For example, `image.shape()` is generally wrong because shape is an attribute, not a method.

## 24.2 Python functions and operations

### `print()` — display a value

    height = 2
    print(height)

Output:

    2

Use print to inspect intermediate results while learning and debugging.

### `type()` — identify the Python type

    pixel = 180
    print(type(pixel))

Output:

    <class 'int'>

This tells us that pixel is a Python integer. It does not tell us the shape of an array.

### `len()` — count items along the outermost level

    pixels = [10, 20, 30, 40]
    print(len(pixels))

Output:

    4

For a nested list, len counts only the outer list:

    matrix = [[1, 2, 3], [4, 5, 6]]
    print(len(matrix))

Output:

    2

There are two rows. To inspect columns or all dimensions, use NumPy's shape.

### Indexing — select an item

    pixels = [10, 20, 30]
    print(pixels[0])

Output:

    10

Python indexing starts at zero. For a 2D NumPy array, use row and column indices:

    image = np.array([[10, 20, 30], [40, 50, 60]])
    print(image[1, 2])

Output:

    60

This selects row 1, column 2: the third value in the second row.

## 24.3 NumPy functions

Start with:

    import numpy as np

The name `np` is a short alias for NumPy. It is only a naming convention.

### A. `np.array()` — create an array

    pixels = np.array([10, 20, 30])
    print(pixels)
    print(pixels.shape)

Output:

    [10 20 30]
    (3,)

It converts a Python sequence into a NumPy array. The shape `(3,)` means one axis containing three values.

You can also specify the data type:

    pixels = np.array([10, 20, 30], dtype=np.uint8)
    print(pixels.dtype)

Output:

    uint8

### B. `np.zeros()` — create an array filled with zero

    black_image = np.zeros((2, 3), dtype=np.uint8)
    print(black_image)

Output:

    [[0 0 0]
     [0 0 0]]

The tuple `(2, 3)` specifies two rows and three columns. For an RGB image in HWC layout:

    rgb_image = np.zeros((2, 3, 3), dtype=np.uint8)

Its shape is `(height, width, channels)` = `(2, 3, 3)`.

### C. `np.ones()` — create an array filled with one

    mask = np.ones((2, 3), dtype=np.uint8)
    print(mask)

Output:

    [[1 1 1]
     [1 1 1]]

This is useful for making simple masks or test arrays. A mask is an array that marks which positions are selected.

### D. `np.arange()` — create a sequence of values

    values = np.arange(6)
    print(values)

Output:

    [0 1 2 3 4 5]

You can provide a start and stop:

    values = np.arange(2, 8)
    print(values)

Output:

    [2 3 4 5 6 7]

The stop value is excluded. You can also provide a step:

    values = np.arange(0, 10, 2)
    print(values)

Output:

    [0 2 4 6 8]

### E. `.shape` — inspect dimensions

    image = np.zeros((2, 3, 3))
    print(image.shape)

Output:

    (2, 3, 3)

Shape describes the size of every axis. It does not tell you what those axes mean; you must know the data layout. Here we created the array as HWC.

### F. `.ndim` — count dimensions/axes

    image = np.zeros((2, 3, 3))
    print(image.ndim)

Output:

    3

There are three axes: height, width and channels.

### G. `.size` — count all elements

    image = np.zeros((2, 3, 3))
    print(image.size)

Output:

    18

The total is 2 × 3 × 3 = 18. Compare:
- `.shape` tells you the size of each axis.
- `.ndim` tells you the number of axes.
- `.size` tells you the total number of elements.

### H. `.dtype` — inspect the data type

    image = np.zeros((2, 3), dtype=np.uint8)
    print(image.dtype)

Output:

    uint8

For image pixels, uint8 commonly stores integer values from 0 to 255. Model inputs often use float32, but always check the model's input requirements.

### I. `.astype()` — convert data type

    image = np.array([[0, 128, 255]], dtype=np.uint8)
    image_float = image.astype(np.float32)

    print(image_float)
    print(image_float.dtype)

Output:

    [[  0. 128. 255.]]
    float32

This changes the representation from integers to floating-point numbers. It does not automatically scale values to the range 0 to 1.

To scale these pixel values to 0–1:

    normalized = image_float / 255.0
    print(normalized)

Output:

    [[0.         0.5019608  1.        ]]

Normalisation is a separate mathematical operation from changing dtype. The correct scaling and mean/std normalisation depend on the model.

### J. `np.transpose()` — reorder axes

    hwc = np.zeros((2, 3, 3))
    chw = np.transpose(hwc, (2, 0, 1))

    print(hwc.shape)
    print(chw.shape)

Output:

    (2, 3, 3)
    (3, 2, 3)

The original axes are:
- axis 0 = height
- axis 1 = width
- axis 2 = channels

The order `(2, 0, 1)` says the new axes should be old axis 2, then old axis 0, then old axis 1. So the new layout is CHW.

### K. `np.stack()` — combine arrays by creating a new axis

    image = np.zeros((3, 2, 2))
    batch = np.stack([image, image], axis=0)

    print(batch.shape)

Output:

    (2, 3, 2, 2)

The original image shape is `(3, 2, 2)`. Stacking two images at axis 0 creates a new batch axis. Both arrays must have compatible, matching shapes.

### L. `np.mean()`, `np.min()` and `np.max()`

These calculate summary values:

    values = np.array([10, 20, 30, 40])

    print(np.mean(values))
    print(np.min(values))
    print(np.max(values))

Output:

    25.0
    10
    40

For an image, mean gives the average pixel value. Minimum and maximum help inspect the range of pixel values.

## 24.4 PyTorch functions

Start with:

    import torch

PyTorch tensors look similar to NumPy arrays, but PyTorch tensors also support automatic differentiation and operations used to train neural networks.

### A. `torch.tensor()` — create a tensor from values

    x = torch.tensor([10, 20, 30])
    print(x)
    print(x.shape)

Output:

    tensor([10, 20, 30])
    torch.Size([3])

A tensor can be created from a list or nested lists. You can specify dtype:

    x = torch.tensor([10, 20, 30], dtype=torch.float32)
    print(x.dtype)

Output:

    torch.float32

### B. `torch.zeros()` and `torch.ones()`

    zeros = torch.zeros((2, 3))
    ones = torch.ones((2, 3))

    print(zeros.shape)
    print(ones)

Output:

    torch.Size([2, 3])
    tensor([[1., 1., 1.],
            [1., 1., 1.]])

These create tensors with the requested shape, filled with zeros or ones.

### C. `torch.randn()` — create random values

    x = torch.randn(2, 3)
    print(x.shape)

Output:

    torch.Size([2, 3])

The values are random samples from a normal distribution. Your actual numbers will differ each time. It is often used to create sample inputs when testing a model.

### D. `unsqueeze(dim)` — insert one axis

    x = torch.tensor([[1, 2, 3],
                      [4, 5, 6]])

    print(x.shape)
    print(x.unsqueeze(0).shape)
    print(x.unsqueeze(1).shape)
    print(x.unsqueeze(2).shape)

Output:

    torch.Size([2, 3])
    torch.Size([1, 2, 3])
    torch.Size([2, 1, 3])
    torch.Size([2, 3, 1])

The dim argument tells PyTorch where to insert the new axis. The number of dimensions increases by one. The number of values remains six.

### E. `squeeze(dim)` — remove an axis whose size is one

    x = torch.zeros((1, 3, 1, 5))

    print(x.squeeze().shape)
    print(x.squeeze(0).shape)
    print(x.squeeze(2).shape)

Output:

    torch.Size([3, 5])
    torch.Size([3, 1, 5])
    torch.Size([1, 3, 5])

With no dim argument, squeeze removes all axes of size one. With a dim argument, it tries to remove only that axis, and only if its size is one. If the selected axis has size greater than one, it remains unchanged.

**Practical warning:** Suppose your model output has shape `(1, 1, 256, 256)`, representing batch, mask-channel, height and width. A blind `squeeze()` changes it to `(256, 256)`, removing both batch and mask-channel axes. If you only intended to remove the batch axis, use `squeeze(0)`.

### F. `reshape()` and `view()` — change tensor shape

    x = torch.arange(6)
    matrix = x.reshape(2, 3)

    print(x.shape)
    print(matrix)
    print(matrix.shape)

Output:

    torch.Size([6])
    tensor([[0, 1, 2],
            [3, 4, 5]])
    torch.Size([2, 3])

The number of elements must remain the same. Six values can become shape (2,3), but not (2,4), because that would require eight values.

PyTorch `view()` can also change shape when the tensor's memory layout permits it:

    matrix = x.view(2, 3)

If view reports that the tensor is not contiguous, use `reshape()` or make the tensor contiguous first when appropriate. Do not use either function to reorder HWC into CHW; use permute for that.

### G. `permute()` — reorder tensor axes

    hwc = torch.zeros((2, 3, 3))
    chw = hwc.permute(2, 0, 1)

    print(hwc.shape)
    print(chw.shape)

Output:

    torch.Size([2, 3, 3])
    torch.Size([3, 2, 3])

This is the PyTorch equivalent of NumPy's axis reordering with `np.transpose()`. It changes the order of axes, not the number of values.

### H. `torch.stack()` versus `torch.cat()`

Both combine tensors, but they do different things.

**Stack creates a new axis:**

    a = torch.zeros(3, 2, 2)
    b = torch.ones(3, 2, 2)

    result = torch.stack([a, b], dim=0)
    print(result.shape)

Output:

    torch.Size([2, 3, 2, 2])

**Cat joins along an axis that already exists:**

    a = torch.zeros(3, 2, 2)
    b = torch.ones(3, 2, 2)

    result = torch.cat([a, b], dim=0)
    print(result.shape)

Output:

    torch.Size([6, 2, 2])

Remember:
- stack: creates a new dimension.
- cat: joins along an existing dimension.
- For cat, all other dimensions must match.

### I. `.float()` and `.to()` — convert tensor dtype or device

    pixels = torch.tensor([0, 128, 255], dtype=torch.uint8)
    pixels_float = pixels.float()

    print(pixels.dtype)
    print(pixels_float.dtype)

Output:

    torch.uint8
    torch.float32

You can also use `.to()` to request a dtype:

    pixels_float = pixels.to(torch.float32)

A tensor may also be moved to a supported device, for example `tensor.to("cpu")` or `tensor.to("cuda")` when CUDA is available. The device must be supported by your environment.

### J. `.mean()`, `.min()`, `.max()`

    x = torch.tensor([10.0, 20.0, 30.0])

    print(x.mean())
    print(x.min())
    print(x.max())

Output:

    tensor(20.)
    tensor(10.)
    tensor(30.)

These are useful for checking input ranges and model outputs.

### K. `.item()` — get a regular Python number from a one-value tensor

    score = torch.tensor(0.85)
    print(score.item())
    print(type(score.item()))

Output:

    0.8500000238418579
    <class 'float'>

A tensor may contain one value but still be a PyTorch tensor. `.item()` extracts that value as a Python number. It is intended for single-element tensors.

## 24.5 Operators used in the lesson

### `@` — matrix multiplication

    A = torch.tensor([[1, 2, 3],
                      [4, 5, 6]])

    B = torch.tensor([[1, 0],
                      [0, 1],
                      [1, 1]])

    print(A @ B)

Output:

    tensor([[ 4,  5],
            [10, 11]])

A has shape (2,3), B has shape (3,2), so the result has shape (2,2). The inner dimensions, 3 and 3, must match.

### `+` — addition and broadcasting

    matrix = torch.zeros((2, 3))
    bias = torch.tensor([1.0, 2.0, 3.0])

    result = matrix + bias
    print(result)

Output:

    tensor([[1., 2., 3.],
            [1., 2., 3.]])

The vector has shape (3,). PyTorch broadcasts it across the two rows. Broadcasting does not mean that a permanent copy of the vector has to be created.

## 24.6 One complete program: follow every shape change

Run this program and predict the output before executing it.

    import numpy as np
    import torch

    # 1. Create one tiny RGB image in NumPy, HWC layout.
    image = np.zeros((2, 3, 3), dtype=np.uint8)
    print("1. NumPy image:", image.shape)

    # 2. Reorder its axes from HWC to CHW.
    chw = np.transpose(image, (2, 0, 1))
    print("2. CHW image:", chw.shape)

    # 3. Convert the NumPy array into a PyTorch tensor.
    tensor = torch.tensor(chw, dtype=torch.float32)
    print("3. PyTorch tensor:", tensor.shape)

    # 4. Add a batch axis at position 0.
    batch = tensor.unsqueeze(0)
    print("4. Batched tensor:", batch.shape)

    # 5. Remove only the batch axis.
    restored = batch.squeeze(0)
    print("5. Restored tensor:", restored.shape)

Expected output:

    1. NumPy image: (2, 3, 3)
    2. CHW image: (3, 2, 3)
    3. PyTorch tensor: torch.Size([3, 2, 3])
    4. Batched tensor: torch.Size([1, 3, 2, 3])
    5. Restored tensor: torch.Size([3, 2, 3])

Shape journey:

    HWC (2, 3, 3)
       |
       | transpose(2, 0, 1)
       v
    CHW (3, 2, 3)
       |
       | torch.tensor(...)
       v
    CHW tensor (3, 2, 3)
       |
       | unsqueeze(0)
       v
    NCHW (1, 3, 2, 3)
       |
       | squeeze(0)
       v
    CHW tensor (3, 2, 3)

Notice that converting NumPy to PyTorch did not change the shape. Adding a batch dimension did. Removing that batch dimension restored the previous shape.

## 24.7 Quick reference table

| Function / attribute | What it does |
|---|---|
| `print(x)` | Displays a value |
| `type(x)` | Reports Python type |
| `len(x)` | Counts outer-level items |
| `np.array(x)` | Creates NumPy array |
| `np.zeros(shape)` | Creates zero-filled NumPy array |
| `np.ones(shape)` | Creates one-filled NumPy array |
| `np.arange(n)` | Creates a numeric sequence |
| `x.shape` | Gives axis sizes |
| `x.ndim` | Gives number of axes |
| `x.size` | Gives total number of elements |
| `x.dtype` | Gives data type |
| `x.astype(dtype)` | Converts NumPy dtype |
| `np.transpose(x, axes)` | Reorders NumPy axes |
| `np.stack(items, axis)` | Combines arrays with a new axis |
| `torch.tensor(x)` | Creates a PyTorch tensor |
| `torch.zeros(shape)` | Creates zero-filled tensor |
| `torch.ones(shape)` | Creates one-filled tensor |
| `torch.randn(shape)` | Creates random normal values |
| `x.unsqueeze(dim)` | Inserts a size-1 axis |
| `x.squeeze(dim)` | Removes size-1 axis/axes |
| `x.reshape(shape)` | Changes tensor shape |
| `x.view(shape)` | Views tensor with another shape when layout permits |
| `x.permute(axes)` | Reorders tensor axes |
| `torch.stack(items)` | Combines tensors with a new axis |
| `torch.cat(items)` | Joins tensors along an existing axis |
| `x.float()` | Converts tensor to float32 |
| `x.to(dtype/device)` | Converts dtype or moves device |
| `x.mean()` | Calculates average |
| `x.min()` / `x.max()` | Finds minimum / maximum |
| `x.item()` | Extracts a Python scalar from a one-element tensor |
| `A @ B` | Matrix multiplication |

## 24.8 Practice questions with answers

1. If `x` has shape (3,4), what is `x.unsqueeze(0)`?  
   **Answer:** (1,3,4).

2. If `x` has shape (1,3,4), what is `x.squeeze(0)`?  
   **Answer:** (3,4).

3. If `x` has shape (2,3,4), what is `x.squeeze(0)`?  
   **Answer:** (2,3,4), because axis 0 has size 2, not 1.

4. If `x` has shape (2,3,4), what is `x.unsqueeze(1)`?  
   **Answer:** (2,1,3,4).

5. Does `unsqueeze()` add new pixel values?  
   **Answer:** No. It adds an axis of size one. The number of elements stays the same.

6. Does `squeeze()` remove pixel values?  
   **Answer:** No. It removes axes of size one. Since those axes have length one, the number of elements stays the same.

7. What is the difference between `stack` and `cat`?  
   **Answer:** Stack creates a new axis; cat joins along an existing axis.

8. Why use `permute(2,0,1)` for HWC to CHW?  
   **Answer:** Because it moves the channel axis (2) to the front, followed by height (0) and width (1).

9. If a tensor has shape (1,3,224,224), how many elements does it contain?  
   **Answer:** 150,528.

10. What is the difference between `.shape`, `.ndim` and `.numel()` in PyTorch?  
    **Answer:** shape gives each axis size, ndim gives the number of axes, and numel() gives total elements.

## 24.9 Your hands-on task

Create a file named `day2_tensor_functions.py`. Without copying the complete program above, write code that:

1. Creates a tensor with shape (3,4).
2. Prints its shape, number of dimensions and number of elements.
3. Adds a dimension at position 0.
4. Adds another dimension at position 2.
5. Prints the shape after each operation.
6. Removes only the dimension you added at position 2.
7. Removes the batch dimension you added at position 0.
8. Converts the tensor to float32.
9. Creates two tensors of shape (2,3), then compares stack and cat along dimension 0.

**Solution hints:** use `torch.zeros`, `.shape`, `.ndim`, `.numel()`, `.unsqueeze()`, `.squeeze()`, `.float()`, `torch.stack()` and `torch.cat()`.

### Complete solution

    import torch

    x = torch.zeros((3, 4))
    print("Original:", x.shape, x.ndim, x.numel())

    x1 = x.unsqueeze(0)
    print("After unsqueeze(0):", x1.shape)

    x2 = x1.unsqueeze(2)
    print("After unsqueeze(2):", x2.shape)

    x3 = x2.squeeze(2)
    print("After squeeze(2):", x3.shape)

    x4 = x3.squeeze(0)
    print("After squeeze(0):", x4.shape)

    x_float = x4.float()
    print("Converted dtype:", x_float.dtype)

    a = torch.zeros((2, 3))
    b = torch.ones((2, 3))

    stacked = torch.stack([a, b], dim=0)
    concatenated = torch.cat([a, b], dim=0)

    print("Stack shape:", stacked.shape)
    print("Cat shape:", concatenated.shape)

Expected shapes:

    Original: torch.Size([3, 4]) 2 12
    After unsqueeze(0): torch.Size([1, 3, 4])
    After unsqueeze(2): torch.Size([1, 3, 1, 4])
    After squeeze(2): torch.Size([1, 3, 4])
    After squeeze(0): torch.Size([3, 4])
    Converted dtype: torch.float32
    Stack shape: torch.Size([2, 2, 3])
    Cat shape: torch.Size([4, 3])

**How to verify your understanding:** Explain why the shape becomes (1,3,1,4) after the two unsqueeze calls. If you can explain which axis was inserted at each step, you understand the core idea.

## 24.10 How this applies to SAM image inference

For an image segmentation model, the input pipeline may need to convert an image from HWC to CHW, convert it to float32, normalise it, and add a batch axis. For example, a single RGB image may move through these shapes:

- Original image: (H,W,3), often uint8.
- Channel-first image: (3,H,W).
- Batched image: (1,3,H,W).
- Model output: depends on the specific model and decoder contract.

The actual image size, normalisation, dtype and output shape must be read from the model's preprocessing and inference interface. Do not assume every SAM implementation uses identical shapes.

**Day 2 rule:** Before passing a tensor into a model, always be able to explain its shape, the meaning of every axis, its dtype and its value range.


---

# 25. More useful functions for image and tensor work

The earlier function guide covers the core Day 2 operations. This section adds other functions you will regularly encounter while preparing images, inspecting model outputs, training models and debugging inference. This is a practical selection, not an exhaustive list of every NumPy or PyTorch API.

## 25.1 More NumPy functions

Start with `import numpy as np`.

### `np.reshape()` — change shape without changing the number of values

    values = np.arange(6)
    matrix = np.reshape(values, (2, 3))
    print(matrix)

Output:

    [[0 1 2]
     [3 4 5]]

Six elements can become (2,3), but not (2,4), because the element count must stay equal.

### `np.expand_dims()` and `np.squeeze()` — add and remove size-one axes

    image = np.zeros((2, 3))
    batch = np.expand_dims(image, axis=0)
    print(batch.shape)                 # (1,2,3)

    restored = np.squeeze(batch, axis=0)
    print(restored.shape)              # (2,3)

These are NumPy's equivalents in purpose to PyTorch's `unsqueeze(0)` and `squeeze(0)`. If the axis specified to NumPy squeeze does not have size one, it raises an error.

### `np.concatenate()` — join along an existing axis

    a = np.zeros((2, 3))
    b = np.ones((2, 3))
    joined = np.concatenate([a, b], axis=0)
    print(joined.shape)

Output: `(4, 3)`.

Compare `np.stack([a, b], axis=0)`, which produces `(2, 2, 3)`. Concatenate joins an existing axis; stack creates a new axis.

### `np.copy()` — make an independent copy

    original = np.array([10, 20, 30])
    copied = original.copy()
    copied[0] = 999
    print(original)  # [10 20 30]
    print(copied)    # [999  20  30]

Use this when you need to modify an array without modifying the original.

### `np.clip()` — limit values to a range

    values = np.array([-10, 50, 300])
    print(np.clip(values, 0, 255))

Output: `[  0  50 255]`.

This can be useful for display pixel values. Do not apply it blindly to model outputs; first understand what those values represent.

### `np.where()` — choose values based on a condition

    values = np.array([10, 80, 150, 240])
    binary = np.where(values >= 128, 1, 0)
    print(binary)

Output: `[0 0 1 1]`.

This creates a simple threshold mask.

### `np.sum()` and the `axis` argument

    image = np.array([[1, 2, 3],
                      [4, 5, 6]])
    print(np.sum(image))           # 21
    print(np.sum(image, axis=0))   # [5 7 9]
    print(np.sum(image, axis=1))   # [6 15]

No axis means reduce all values. axis=0 adds down rows, giving one result per column. axis=1 adds across columns, giving one result per row. The axis argument tells NumPy which dimension to reduce.

### `np.random.seed()` and `np.random.rand()`

    np.random.seed(7)
    sample = np.random.rand(2, 3)
    print(sample.shape)  # (2,3)

The values are random decimals in [0,1). Setting a seed makes a sequence repeatable in the same setup, which helps with reproducible experiments.

## 25.2 More PyTorch functions

Start with `import torch`.

### `torch.arange()` — create a sequence tensor

    print(torch.arange(2, 10, 2))

Output: `tensor([2, 4, 6, 8])`.

The stop value is excluded, like Python range and NumPy arange.

### `torch.rand()` and `torch.manual_seed()`

    torch.manual_seed(42)
    a = torch.rand(2, 3)
    torch.manual_seed(42)
    b = torch.rand(2, 3)
    print(torch.equal(a, b))  # True

rand creates random floating-point values in [0,1). Resetting the seed makes this example repeatable. Exact reproducibility across hardware and library versions is not guaranteed for every operation.

### `torch.zeros_like()`, `torch.ones_like()` and `torch.rand_like()`

    x = torch.zeros((2, 3))
    print(torch.ones_like(x).shape)  # torch.Size([2,3])
    print(torch.rand_like(x).shape)  # torch.Size([2,3])

These create tensors using an existing tensor's shape and, by default, compatible dtype and device. They are handy when constructing matching test data.

### `.numel()` — count all elements

    x = torch.zeros((2, 3, 4))
    print(x.numel())  # 24

This is PyTorch's equivalent in purpose to NumPy's `.size`.

### `.flatten()` — combine dimensions into one

    image = torch.arange(6).reshape(2, 3)
    print(image.flatten())
    print(image.flatten().shape)

Output:

    tensor([0, 1, 2, 3, 4, 5])
    torch.Size([6])

You can keep the first axis and flatten the rest:

    x = torch.zeros((2, 3, 4))
    print(x.flatten(start_dim=1).shape)  # torch.Size([2,12])

### `.transpose()` — swap two axes

    x = torch.zeros((2, 3, 4))
    print(x.transpose(0, 1).shape)  # torch.Size([3,2,4])

It swaps exactly two axes. Use `permute()` when you need to specify a complete axis order.

### `.contiguous()` and `.is_contiguous()` — understand memory layout

    x = torch.zeros((2, 3, 4))
    y = x.permute(0, 2, 1)
    print(y.shape)              # torch.Size([2,4,3])
    print(y.is_contiguous())    # commonly False

    z = y.contiguous()
    print(z.is_contiguous())    # True

permute can change the logical axis order without rearranging the underlying storage into a contiguous layout. contiguous creates a contiguous copy when needed. Use it when an operation or native interface requires contiguous storage, not automatically after every operation.

### `.clone()` — copy tensor data

    original = torch.tensor([1, 2, 3])
    copied = original.clone()
    copied[0] = 99
    print(original)  # tensor([1, 2, 3])
    print(copied)    # tensor([99, 2, 3])

A simple assignment such as `copied = original` does not create a new data copy. clone does. A clone can still remain connected to PyTorch's gradient graph.

### `.detach()` — disconnect from gradient tracking

    x = torch.tensor([2.0], requires_grad=True)
    y = x * 3
    z = y.detach()
    print(y.requires_grad)  # True
    print(z.requires_grad)  # False

PyTorch tracks operations on tensors that require gradients. detach returns a tensor disconnected from that gradient history. It is useful when inspecting values without carrying their training graph forward.

### `torch.no_grad()` — turn off gradient recording in a block

    x = torch.tensor([2.0], requires_grad=True)
    with torch.no_grad():
        y = x * 3
    print(y.requires_grad)  # False

This is commonly used during inference when gradients are not needed, reducing memory and computation for gradient tracking. You may also see `torch.inference_mode()`, a stronger inference-oriented context manager.

### `.sum()`, `.mean()` and `.std()`

    x = torch.tensor([[1.0, 2.0],
                      [3.0, 4.0]])
    print(x.sum())          # tensor(10.)
    print(x.mean())         # tensor(2.5000)
    print(x.sum(dim=0))     # tensor([4., 6.])
    print(x.mean(dim=1))    # tensor([1.5000, 3.5000])

These reduce values. With dim=0, the rows are reduced; with dim=1, the columns are reduced. std calculates standard deviation, a measure of spread; its correction setting matters for small samples.

### `.argmax()` — get the index of the largest value

    scores = torch.tensor([0.1, 0.7, 0.2])
    print(scores.argmax().item())  # 1

The largest score is 0.7 at index 1. A classifier can use this to select the highest-scoring class, then map that index to a class name.

### `.clamp()` — limit values to a range

    x = torch.tensor([-2.0, 0.5, 4.0])
    print(x.clamp(0.0, 1.0))

Output: `tensor([0.0000, 0.5000, 1.0000])`.

Use this only when limiting the range is part of the intended processing. Do not clamp raw model outputs without understanding their meaning.

### `.device`, `.cpu()` and `.to()` — inspect and move tensors

    x = torch.tensor([1.0, 2.0])
    print(x.device)       # cpu on a normal CPU setup
    cpu_copy = x.cpu()
    print(cpu_copy.device)

device tells you where the tensor lives. to(device) moves it to a supported device; cpu() moves it to CPU. A GPU tensor generally needs to be moved to CPU before conversion to NumPy.

### `torch.from_numpy()` and `.numpy()` — convert between libraries

    array = np.array([1, 2, 3], dtype=np.float32)
    tensor = torch.from_numpy(array)
    print(tensor)  # tensor([1., 2., 3.])

from_numpy shares memory with the NumPy array: changing one may change the other. torch.tensor(array), in contrast, normally creates a copy.

For the reverse conversion, a CPU tensor that does not require gradients can use `tensor.numpy()`. A robust general pattern for a tensor that may be on an accelerator or tracked by autograd is:

    array_again = tensor.detach().cpu().numpy()

### `torch.where()` — select values using a condition

    x = torch.tensor([10, 80, 150, 240])
    binary = torch.where(x >= 128, 1, 0)
    print(binary)  # tensor([0, 0, 1, 1])

This creates a threshold-based binary mask. Real segmentation postprocessing depends on the model's output and threshold definition.

## 25.3 NumPy and PyTorch equivalents

| Goal | NumPy | PyTorch |
|---|---|---|
| Insert axis | `np.expand_dims(x, axis=0)` | `x.unsqueeze(0)` |
| Remove size-1 axis | `np.squeeze(x, axis=0)` | `x.squeeze(0)` |
| Reorder axes | `np.transpose(x, (2,0,1))` | `x.permute(2,0,1)` |
| Change shape | `np.reshape(x, shape)` | `x.reshape(shape)` |
| Create new axis while combining | `np.stack(items, axis=0)` | `torch.stack(items, dim=0)` |
| Join existing axis | `np.concatenate(items, axis=0)` | `torch.cat(items, dim=0)` |
| Count elements | `x.size` | `x.numel()` |
| Convert dtype | `x.astype(np.float32)` | `x.float()` / `x.to(torch.float32)` |
| Average | `np.mean(x)` | `x.mean()` |
| Limit range | `np.clip(x, 0, 1)` | `x.clamp(0, 1)` |

## 25.4 A reusable tensor inspection function

    def inspect_tensor(name, x):
        print("\\nName:", name)
        print("Shape:", tuple(x.shape))
        print("Dimensions:", x.ndim)
        print("Elements:", x.numel())
        print("Dtype:", x.dtype)
        print("Device:", x.device)
        print("Contiguous:", x.is_contiguous())
        print("Requires gradients:", x.requires_grad)

    sample = torch.randn(1, 3, 224, 224)
    inspect_tensor("model input", sample)

This prints structural information that is useful when debugging a model input. For a non-empty tensor, also inspect `x.min().item()` and `x.max().item()` to understand the value range.

## 25.5 What to master now and what to revisit later

**Master during Day 2:** shape, ndim, numel/size, dtype, indexing, zeros, ones, arange, reshape, unsqueeze, squeeze, transpose, permute, stack, cat, float/to, mean, min, max and item.

**Become familiar now; practise more in later lessons:** detach, no_grad, clone, contiguous, argmax, clamp, where, std, device movement and NumPy/PyTorch memory sharing. These become especially useful during training, evaluation and deployment.

**Day 2 learning rule:** Do not memorise a function name alone. For every function, know its input, what it changes, what it returns, and whether it changes shape, values, dtype, device or gradient tracking.
