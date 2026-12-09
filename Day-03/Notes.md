# Day 03 — Linear Algebra for Machine Learning

**Previously studied:** Linear algebra and vector operations have been part of your earlier Transformer learning. This chapter provides a rigorous reference for the operations that appear in embeddings, neural layers and attention.

## 1. Vectors and geometric meaning
A vector is an ordered collection of numbers. It can represent a point, direction or feature representation. In ML, a 768-dimensional embedding is a vector with 768 learned features.

For a=[1,2], its Euclidean length is sqrt(1²+2²)=sqrt(5).

## 2. Dot product
For a=[a1,...,an] and b=[b1,...,bn]:

    a·b = sum_i (a_i * b_i)

For a=[1,2] and b=[3,4], dot product = 1×3 + 2×4 = 11.

The dot product is used in linear layers and attention. A large positive dot product often indicates alignment in the represented space, but its interpretation depends on learned projections and normalization.

## 3. Norms and normalization
L2 norm: ||x||2 = sqrt(sum_i x_i²).  
L1 norm: ||x||1 = sum_i |x_i|.

A unit-normalized vector is x/||x||2, provided the norm is nonzero. Normalization changes magnitude while preserving direction. Similarity comparisons may use dot product or cosine similarity:

    cosine(a,b) = (a·b) / (||a||2 ||b||2)

Cosine similarity focuses on angle rather than raw magnitude.

## 4. Matrices as transformations
A matrix maps one vector space to another. If x has n features and W has shape (n,m), then xW produces m output features. A learned linear layer is a matrix transformation plus bias.

Composition of matrices corresponds to composing linear transformations. Matrix multiplication is associative but not generally commutative: AB is usually not equal to BA.

## 5. Orthogonality
Two vectors are orthogonal when their dot product is zero. Orthogonal directions have no projection onto one another. Orthogonality appears in geometry, initialization and some representation-learning methods.

## 6. NumPy lab
    import numpy as np
    a = np.array([1., 2.])
    b = np.array([3., 4.])
    print(a @ b)                 # 11.0
    print(np.linalg.norm(a))     # sqrt(5)
    print(a / np.linalg.norm(a)) # unit vector

## 7. Connection to attention
Attention calculates compatibility between queries and keys using dot products. If Q has shape (B,Lq,d) and K has shape (B,Lk,d), then QKᵀ produces (B,Lq,Lk). The dot product is the fundamental operation repeated for every query-key pair.

## 8. Interview questions
1. Dot product? Sum of pairwise component products.
2. L2 norm? Euclidean magnitude.
3. Cosine similarity vs dot product? Cosine normalizes magnitude and compares angle.
4. Why matrix multiplication in neural networks? It applies learned linear transformations efficiently.
5. Is matrix multiplication commutative? No, generally AB ≠ BA.
6. What does orthogonal mean? Dot product is zero.

## Practice
Compute dot([2,-1],[3,4]) = 6-4 = 2. Normalize [3,4]: norm 5, result [0.6,0.8].

## Next lesson
Day 04 develops probability and statistics used in model outputs, uncertainty, datasets and evaluation.


## 9. Coding ladder: write linear algebra functions yourself

Do not begin by memorizing a NumPy command. First understand what the operation calculates.

### Step A — Dot product with ordinary Python

    def dot_product(a, b):
        if len(a) != len(b):
            raise ValueError("vectors must have the same length")
        total = 0
        for i in range(len(a)):
            total += a[i] * b[i]
        return total

    print(dot_product([1, 2], [3, 4]))  # 11

Trace it by hand: 1×3=3, 2×4=8, total 3+8=11.

### Step B — Use NumPy after understanding the loop

    import numpy as np
    a = np.array([1., 2.])
    b = np.array([3., 4.])
    print(a @ b)  # 11.0

The @ operator means matrix multiplication; for two vectors it calculates their dot product.

### Step C — Matrix times vector

    matrix = np.array([[1., 2.], [3., 4.]])
    vector = np.array([10., 20.])
    print(matrix @ vector)  # [50., 110.]

The first result is 1×10 + 2×20 = 50. The second is 3×10 + 4×20 = 110.

### Step D — Create a reusable shape check

    def matrix_vector_multiply(matrix, vector):
        if matrix.shape[1] != vector.shape[0]:
            raise ValueError("matrix columns must match vector length")
        return matrix @ vector

### Your practice
1. Change the vectors and calculate the answer on paper first.
2. Pass vectors of different lengths to dot_product; observe the error.
3. Multiply a (2,3) matrix by a (3,) vector. Predict the output shape.
4. Try multiplying a (2,3) matrix by a (4,) vector. Explain why it fails.

**Bridge to attention:** Attention repeatedly compares query vectors with key vectors. Once you can write and debug dot products and matrix multiplication, the core attention calculation becomes much easier to understand.


---

# 10. Classroom expansion — understand linear algebra before using library functions

Linear algebra is the language used by neural networks to transform numbers. A neural network does not learn by memorising a list of answers. It learns numerical parameters (weights and biases) that transform input features into useful outputs.

## 10.1 What is a vector?

A vector is an ordered list of numbers.

    x = [2, 4, 6]

Think of it as three measurements describing one object. In an ML model, the values might represent colour information, measurements, or learned features.

A vector has:
- values/components: 2, 4 and 6;
- length: 3 components;
- shape in NumPy/PyTorch: (3,);
- dimension: 3.

The word *dimension* can mean the number of components in a vector, while *rank/ndim* refers to the number of axes in an array. A vector with three components has shape (3,) and rank 1.

## 10.2 What is a dot product?

A dot product multiplies corresponding components and adds the products.

For:

    a = [1, 2, 3]
    b = [4, 5, 6]

Calculate:

    a · b = 1×4 + 2×5 + 3×6
          = 4 + 10 + 18
          = 32

![Dot product illustration](images/dot-product.svg)

The two vectors must have the same number of components. The result is one number (a scalar).

Why is this useful? A neuron can compare input features with learned weights by multiplying matching values and adding them. Attention uses dot products to compare query vectors with key vectors.

## 10.3 What is a vector magnitude (norm)?

A norm tells us the size or length of a vector.

**L1 norm:** add the absolute values.

    x = [3, -4]
    L1 = |3| + |-4| = 7

**L2 norm:** square each value, add them, then take the square root.

    L2 = sqrt(3² + (-4)²)
       = sqrt(9 + 16)
       = 5

L2 norm is the ordinary geometric length. A zero vector has norm zero.

## 10.4 What is normalization?

Normalization changes the magnitude of a non-zero vector to one by dividing every component by its L2 norm.

    x = [3, 4]
    norm = 5
    normalized = [3/5, 4/5]
               = [0.6, 0.8]

The direction stays the same, but the length becomes one. Do not normalize every tensor automatically: use the normalization expected by the algorithm or model.

## 10.5 What is cosine similarity?

Cosine similarity compares the angle between two vectors:

    cosine(a,b) = dot(a,b) / (norm(a) * norm(b))

For non-zero vectors:
- 1 means same direction;
- 0 means perpendicular;
- -1 means opposite direction.

It focuses on direction rather than raw magnitude. Cosine similarity is commonly used for comparing embeddings. If either vector is zero, the formula is undefined; practical code should handle that case.

## 10.6 What is a matrix?

A matrix is a rectangular grid of numbers.

    A = [[1, 2, 3],
         [4, 5, 6]]

Its shape is (2,3): two rows and three columns. A matrix can represent a group of vectors, a collection of image values, or a learned transformation.

## 10.7 Matrix-vector multiplication

A matrix can transform an input vector into an output vector.

    A = [[1, 2],
         [3, 4]]

    x = [10, 20]

    A @ x = [1×10 + 2×20,
             3×10 + 4×20]
          = [50, 110]

Shape rule:

    (2,2) @ (2,) -> (2,)

The number of columns in the matrix must equal the length of the vector.

## 10.8 Matrix-matrix multiplication

If A has shape (m,n) and B has shape (n,p), then:

    (m,n) @ (n,p) -> (m,p)

![Matrix multiplication shape rule](images/matrix-multiplication-shapes.svg)

The inside dimensions must match. The outside dimensions become the output shape.

Example:

    A = [[1, 2, 3],
         [4, 5, 6]]

    B = [[1, 0],
         [0, 1],
         [1, 1]]

    A @ B = [[4, 5],
             [10, 11]]

A has shape (2,3), B has shape (3,2), and the output has shape (2,2).

Matrix multiplication is generally not commutative: A @ B is usually not equal to B @ A. Sometimes one order is valid and the other is not.

## 10.9 What is a transpose?

Transpose swaps rows and columns for a 2D matrix.

    A = [[1, 2, 3],
         [4, 5, 6]]

    A.T = [[1, 4],
           [2, 5],
           [3, 6]]

The shape changes from (2,3) to (3,2).

For a 2D matrix, transpose is straightforward. For higher-dimensional tensors, you need to be explicit about which axes are being swapped or reordered.

## 10.10 What does orthogonal mean?

Two vectors are orthogonal if their dot product is zero.

    a = [1, 0]
    b = [0, 1]

    a · b = 1×0 + 0×1 = 0

They point in perpendicular directions. In geometry, their projection onto each other is zero.

---

# 11. Python functions for implementing linear algebra

Before NumPy, write the operations yourself. This helps you understand what library functions are doing.

## 11.1 `sum()` — add values

    values = [1, 2, 3, 4]
    print(sum(values))

Output:

    10

The dot product can be understood as multiply first, then sum.

## 11.2 `abs()` — absolute value

    print(abs(-7))

Output:

    7

Absolute value removes the negative sign. It is used in L1 norm.

## 11.3 `range()` — loop over indices

    for i in range(3):
        print(i)

Output:

    0
    1
    2

range(3) produces indices 0, 1 and 2. It is useful when writing a dot product manually.

## 11.4 `zip()` — iterate over two sequences together

    a = [1, 2, 3]
    b = [4, 5, 6]

    for x, y in zip(a, b):
        print(x, y)

Output:

    1 4
    2 5
    3 6

zip pairs values at the same position. By default it stops when the shortest sequence ends, so validate lengths if unequal vectors should be rejected.

## 11.5 Write dot product yourself

    def dot_product(a, b):
        if len(a) != len(b):
            raise ValueError("Vectors must have equal lengths")

        total = 0
        for x, y in zip(a, b):
            total += x * y
        return total

    print(dot_product([1, 2, 3], [4, 5, 6]))

Output:

    32

Explanation:
1. Check that both vectors have the same number of values.
2. Start total at zero.
3. zip pairs corresponding values.
4. Multiply each pair.
5. Add each product to total.
6. Return the final scalar.

---

# 12. NumPy linear algebra functions

Start with:

    import numpy as np

NumPy gives efficient operations over arrays. For numerical work, these are preferable to manually writing Python loops in most cases.

## 12.1 `np.dot(a, b)` — dot product or matrix multiplication

For two 1D vectors:

    a = np.array([1, 2, 3])
    b = np.array([4, 5, 6])
    print(np.dot(a, b))

Output:

    32

For 2D matrices, np.dot performs matrix multiplication. For clarity, the @ operator is often easier to read when you mean matrix multiplication.

## 12.2 `np.matmul(a, b)` and `@`

    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])

    print(np.matmul(A, B))
    print(A @ B)

Both produce:

    [[19 22]
     [43 50]]

For 2D arrays, @ and np.matmul perform matrix multiplication. This is not element-by-element multiplication.

## 12.3 `*` versus `@` — a critical difference

    A = np.array([[1, 2],
                  [3, 4]])
    B = np.array([[5, 6],
                  [7, 8]])

    print(A * B)
    print(A @ B)

Output:

    [[ 5 12]
     [21 32]]

    [[19 22]
     [43 50]]

- `*` multiplies matching elements (element-wise).
- `@` performs matrix multiplication (row-by-column).

This distinction is essential when implementing neural-network calculations.

## 12.4 `np.linalg.norm()` — calculate vector or matrix norm

    x = np.array([3.0, 4.0])
    print(np.linalg.norm(x))

Output:

    5.0

By default this calculates the Euclidean norm for a vector. NumPy also supports other norm types through the `ord` argument.

    print(np.linalg.norm(x, ord=1))  # 7.0
    print(np.linalg.norm(x, ord=2))  # 5.0

## 12.5 `np.linalg.solve()` — solve a system of linear equations

Suppose:

    2x + y = 5
    x + 3y = 6

Represent it as A @ solution = b:

    A = np.array([[2.0, 1.0],
                  [1.0, 3.0]])
    b = np.array([5.0, 6.0])

    solution = np.linalg.solve(A, b)
    print(solution)

Output:

    [1.8 1.4]

This solves for x=1.8 and y=1.4. It requires a suitable square, non-singular coefficient matrix. It is usually preferable to explicitly calculating an inverse just to solve a system.

## 12.6 `np.linalg.inv()` — matrix inverse

    A = np.array([[2.0, 0.0],
                  [0.0, 4.0]])
    inverse = np.linalg.inv(A)
    print(inverse)

Output:

    [[0.5  0.  ]
     [0.   0.25]]

An inverse matrix reverses a transformation when the matrix is invertible. Not every matrix has an inverse. In practical numerical code, use solve for solving A x = b rather than calculating inv(A) @ b.

## 12.7 `np.linalg.det()` — determinant

    A = np.array([[2.0, 0.0],
                  [0.0, 4.0]])
    print(np.linalg.det(A))

Output:

    8.0

For a square matrix, a zero determinant means the matrix is singular and has no inverse. Determinants have deeper geometric meaning: they describe signed volume scaling.

## 12.8 `np.linalg.svd()` — singular value decomposition

    A = np.array([[3.0, 0.0],
                  [0.0, 2.0]])
    U, S, Vt = np.linalg.svd(A)

    print(S)

Output:

    [3. 2.]

SVD decomposes a matrix into factors that reveal important directions and scaling. It is used in dimensionality reduction, compression and numerical analysis. You do not need to master SVD today; understand what problem it helps solve.

## 12.9 `np.mean()`, `np.sum()`, `np.min()`, `np.max()`

    x = np.array([1.0, 2.0, 3.0, 4.0])
    print(np.sum(x))   # 10.0
    print(np.mean(x))  # 2.5
    print(np.min(x))   # 1.0
    print(np.max(x))   # 4.0

These summary functions help inspect data and calculate simple statistics.

---

# 13. PyTorch functions for linear algebra

Start with:

    import torch

## 13.1 `torch.dot()` — dot product of two 1D tensors

    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([4.0, 5.0, 6.0])

    print(torch.dot(a, b))

Output:

    tensor(32.)

torch.dot expects two 1D tensors with the same number of elements.

## 13.2 `torch.matmul()` and `@` — matrix multiplication

    A = torch.tensor([[1.0, 2.0],
                      [3.0, 4.0]])
    B = torch.tensor([[5.0, 6.0],
                      [7.0, 8.0]])

    print(torch.matmul(A, B))
    print(A @ B)

Output:

    tensor([[19., 22.],
            [43., 50.]])

For 2D matrices, both perform matrix multiplication. torch.matmul also supports batched matrix multiplication with higher-dimensional tensors.

## 13.3 `torch.mm()` — 2D matrix multiplication

    A = torch.randn(2, 3)
    B = torch.randn(3, 4)
    C = torch.mm(A, B)
    print(C.shape)

Output:

    torch.Size([2, 4])

torch.mm is specifically for two 2D matrices. Use torch.matmul or @ when you need an operation that also supports batches.

## 13.4 `torch.bmm()` — batched matrix multiplication

    A = torch.randn(2, 3, 4)
    B = torch.randn(2, 4, 5)
    C = torch.bmm(A, B)
    print(C.shape)

Output:

    torch.Size([2, 3, 5])

There are two batches. In each batch, a (3,4) matrix multiplies a (4,5) matrix to produce (3,5). bmm requires 3D tensors with matching batch size. torch.matmul is more general and also supports broadcasting.

## 13.5 `torch.linalg.vector_norm()` — vector norm

    x = torch.tensor([3.0, 4.0])
    print(torch.linalg.vector_norm(x))

Output:

    tensor(5.)

This computes vector magnitude. You can specify the norm order:

    print(torch.linalg.vector_norm(x, ord=1))  # tensor(7.)

## 13.6 `torch.nn.functional.normalize()` — normalize along a dimension

    import torch.nn.functional as F

    x = torch.tensor([[3.0, 4.0]])
    unit = F.normalize(x, p=2, dim=1)
    print(unit)

Output:

    tensor([[0.6000, 0.8000]])

dim=1 means normalize across the feature dimension of each row. F.normalize includes a small epsilon to avoid division by zero.

## 13.7 `torch.nn.functional.cosine_similarity()` — compare vector directions

    import torch.nn.functional as F

    a = torch.tensor([[1.0, 0.0]])
    b = torch.tensor([[0.8, 0.6]])

    print(F.cosine_similarity(a, b, dim=1))

Output:

    tensor([0.8000])

It computes cosine similarity along the selected dimension. In this example, the result is 0.8.

## 13.8 `torch.sum()`, `torch.mean()` and `dim`

    x = torch.tensor([[1.0, 2.0],
                      [3.0, 4.0]])

    print(torch.sum(x))       # tensor(10.)
    print(torch.sum(x, dim=0))  # tensor([4., 6.])
    print(torch.sum(x, dim=1))  # tensor([3., 7.])
    print(torch.mean(x))      # tensor(2.5000)

dim identifies which axis is reduced. This same idea appears in loss calculations, feature aggregation and attention.

## 13.9 `torch.transpose()`, `torch.t()` and `permute()`

    x = torch.arange(6).reshape(2, 3)
    print(x.T.shape)                 # torch.Size([3, 2])
    print(torch.transpose(x, 0, 1).shape)  # torch.Size([3, 2])

For a 2D tensor, `.T` swaps rows and columns. `torch.t()` is also a 2D transpose operation. For a tensor with more axes, use `permute()` to specify the full axis order or `transpose(dim0, dim1)` to swap two axes.

## 13.10 `torch.linalg.solve()` and `torch.linalg.inv()`

    A = torch.tensor([[2.0, 1.0],
                      [1.0, 3.0]])
    b = torch.tensor([5.0, 6.0])

    print(torch.linalg.solve(A, b))

Output:

    tensor([1.8000, 1.4000])

As in NumPy, solve is the preferred direct operation for A x = b. An inverse exists only for an invertible matrix.

---

# 14. Broadcasting — why shapes can work without explicit loops

Broadcasting allows compatible dimensions to behave as if expanded for an operation.

Example:

    matrix = torch.zeros((2, 3))
    bias = torch.tensor([10.0, 20.0, 30.0])
    print(matrix + bias)

Output:

    tensor([[10., 20., 30.],
            [10., 20., 30.]])

The vector of shape (3,) is applied to each row. PyTorch compares shapes from the right. Dimensions must be equal, or one of them must be 1, or one side must be missing.

A second example:

    x = torch.zeros((2, 3, 4))
    y = torch.ones((4,))
    print((x + y).shape)

Output:

    torch.Size([2, 3, 4])

The trailing dimension 4 matches. The vector is applied across the last axis.

An incompatible example:

    a = torch.zeros((2, 3))
    b = torch.zeros((4,))

    # a + b raises a shape mismatch error

The trailing dimensions 3 and 4 do not match and neither is 1.

---

# 15. Connection to a neural network layer

A simple fully connected layer performs:

    output = input @ weights + bias

Suppose one input has 3 features and the layer has 2 output units:

    input  shape = (1, 3)
    weights shape = (3, 2)
    bias shape = (2,)
    output shape = (1, 2)

Example:

    x = torch.tensor([[1.0, 2.0, 3.0]])
    W = torch.tensor([[1.0, 0.0],
                      [0.0, 1.0],
                      [1.0, 1.0]])
    bias = torch.tensor([0.5, -0.5])

    output = x @ W + bias
    print(output)

Output:

    tensor([[4.5000, 4.5000]])

This is the basic idea behind a linear layer. The weights and bias are learned during training. In PyTorch, the standard module is:

    layer = torch.nn.Linear(in_features=3, out_features=2)
    output = layer(x)
    print(output.shape)  # torch.Size([1, 2])

PyTorch stores the layer's weight matrix internally in shape (out_features, in_features), and performs the equivalent transformation. The module also owns a bias by default.

---

# 16. Complete practical lab — implement and compare linear algebra

Save as `day3_linear_algebra_lab.py`.

    import numpy as np
    import torch
    import torch.nn.functional as F

    # 1. Vectors and dot product
    a_np = np.array([1.0, 2.0, 3.0])
    b_np = np.array([4.0, 5.0, 6.0])
    print("NumPy dot:", np.dot(a_np, b_np))

    a_t = torch.tensor([1.0, 2.0, 3.0])
    b_t = torch.tensor([4.0, 5.0, 6.0])
    print("PyTorch dot:", torch.dot(a_t, b_t).item())

    # 2. Norm and unit normalization
    vector = np.array([3.0, 4.0])
    norm = np.linalg.norm(vector)
    print("L2 norm:", norm)
    print("Unit vector:", vector / norm)

    # 3. Matrix multiplication
    A = np.array([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])
    B = np.array([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 1.0]])
    print("Matrix product:\\n", A @ B)

    # 4. Show element-wise multiply is different
    print("Element-wise A[:1] * A[:1]:", A[:1] * A[:1])

    # 5. Batched matrix multiplication in PyTorch
    batch_a = torch.randn(2, 3, 4)
    batch_b = torch.randn(2, 4, 5)
    batch_result = torch.bmm(batch_a, batch_b)
    print("Batched result shape:", batch_result.shape)

    # 6. Cosine similarity
    left = torch.tensor([[1.0, 0.0]])
    right = torch.tensor([[0.8, 0.6]])
    print("Cosine similarity:",
          F.cosine_similarity(left, right, dim=1).item())

    # 7. Linear layer
    layer = torch.nn.Linear(3, 2)
    sample = torch.randn(4, 3)  # batch of 4, 3 features each
    prediction = layer(sample)
    print("Linear layer output shape:", prediction.shape)

Expected key outputs:
- NumPy dot: 32.0
- PyTorch dot: 32.0
- L2 norm: 5.0
- Unit vector: [0.6 0.8]
- Matrix product: [[4. 5.] [10. 11.]]
- Batched result shape: torch.Size([2, 3, 5])
- Cosine similarity: approximately 0.8
- Linear layer output shape: torch.Size([4, 2])

The random tensor values and learned layer values vary between runs. The shapes and deterministic calculations should match.

---

# 17. Assignment — solve first, then compare with the complete answers

## Task 1 — Manual dot product

Write a Python function that:
- checks that vector lengths match;
- multiplies corresponding values;
- adds the products;
- returns the result.

Test with [2,-1,3] and [4,5,2].

**Answer:** 2×4 + (-1)×5 + 3×2 = 8 - 5 + 6 = 9.

## Task 2 — Norms

For x=[3,4]:
- calculate L1 norm;
- calculate L2 norm;
- normalize x using L2 norm.

**Answer:** L1=7, L2=5, unit vector=[0.6,0.8].

## Task 3 — Matrix multiplication shape

A has shape (4,3), B has shape (3,5). What is the output shape?

**Answer:** (4,5). The inner dimension 3 matches.

## Task 4 — Find the invalid multiplication

Can a matrix of shape (4,3) multiply a matrix of shape (2,5)?

**Answer:** No. Inner dimensions 3 and 2 do not match.

## Task 5 — Element-wise versus matrix multiplication

Create two 2×2 matrices and print both A*B and A@B. Explain why the results differ.

**Answer:** * multiplies corresponding positions; @ performs row-column dot products.

## Task 6 — Cosine similarity

Calculate cosine similarity between [1,0] and [0,1].

**Answer:** 0. They are orthogonal.

## Task 7 — Batch matrix multiplication

Create tensors A=(2,3,4) and B=(2,4,6). Use torch.bmm. What is the output shape?

**Answer:** (2,3,6).

## Task 8 — Linear layer

Create torch.nn.Linear(4,3). Pass a batch with shape (5,4). What is the output shape?

**Answer:** (5,3): five examples, three output features each.

## 17.1 Complete assignment solution code

    import numpy as np
    import torch
    import torch.nn.functional as F

    def manual_dot(a, b):
        if len(a) != len(b):
            raise ValueError("Vectors must have equal lengths")
        total = 0
        for x, y in zip(a, b):
            total += x * y
        return total

    print("Task 1:", manual_dot([2, -1, 3], [4, 5, 2]))

    x = np.array([3.0, 4.0])
    l1 = np.linalg.norm(x, ord=1)
    l2 = np.linalg.norm(x, ord=2)
    unit = x / l2
    print("Task 2:", l1, l2, unit)

    A = torch.randn(4, 3)
    B = torch.randn(3, 5)
    print("Task 3:", (A @ B).shape)

    try:
        invalid = torch.randn(4, 3) @ torch.randn(2, 5)
    except RuntimeError as error:
        print("Task 4: multiplication rejected due to incompatible inner dimensions")

    M = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    N = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    print("Task 5 element-wise:\\n", M * N)
    print("Task 5 matrix product:\\n", M @ N)

    u = torch.tensor([[1.0, 0.0]])
    v = torch.tensor([[0.0, 1.0]])
    print("Task 6:", F.cosine_similarity(u, v, dim=1))

    batch_a = torch.randn(2, 3, 4)
    batch_b = torch.randn(2, 4, 6)
    print("Task 7:", torch.bmm(batch_a, batch_b).shape)

    layer = torch.nn.Linear(4, 3)
    batch = torch.randn(5, 4)
    print("Task 8:", layer(batch).shape)

Expected key output:

    Task 1: 9
    Task 2: 7.0 5.0 [0.6 0.8]
    Task 3: torch.Size([4, 5])
    Task 4: multiplication rejected due to incompatible inner dimensions
    Task 7: torch.Size([2, 3, 6])
    Task 8: torch.Size([5, 3])

Task 5 values are deterministic because M and N are fixed:
- Element-wise: [[5,12],[21,32]]
- Matrix product: [[19,22],[43,50]]

Task 6 returns a value equal to zero (up to floating-point representation).

---

# 18. Debugging checklist for linear algebra

When an operation fails, inspect the shapes before changing the code.

1. For dot product, check both vectors have equal length.
2. For A @ B, check the last dimension of A matches the second-last dimension of B for matrices.
3. Distinguish element-wise `*` from matrix multiplication `@`.
4. Check dtype: integer, float32 and float64 may behave differently in mixed operations.
5. Check device: tensors on CPU and GPU cannot generally be combined in one operation without moving them.
6. For batched multiplication, check the batch dimensions correspond or are broadcastable when using matmul.
7. For normalization, guard against zero vectors.
8. When using a linear layer, input's last dimension must equal `in_features`.

Useful inspection:

    print("shape:", x.shape)
    print("dtype:", x.dtype)
    print("device:", x.device)

---

# 19. Interview questions with answers

**1. What is a vector?** An ordered one-dimensional collection of numbers.

**2. What is a dot product?** Multiply corresponding vector components and sum the products.

**3. What is a norm?** A measure of vector magnitude or length.

**4. L1 versus L2 norm?** L1 sums absolute values; L2 is the square root of the sum of squared values.

**5. What is normalization?** Scaling a non-zero vector, often to unit length, by dividing by its norm.

**6. What does cosine similarity measure?** The cosine of the angle between two non-zero vectors; it focuses on direction.

**7. What does orthogonal mean?** The dot product is zero.

**8. What is the matrix multiplication shape rule?** (m,n) @ (n,p) produces (m,p).

**9. Is matrix multiplication commutative?** Generally no. AB is not usually BA.

**10. Difference between * and @?** * is element-wise multiplication for arrays/tensors; @ is matrix multiplication.

**11. What is broadcasting?** Compatible dimensions are logically expanded for an operation, avoiding explicit loops.

**12. What does a linear layer do?** It computes a learned affine transformation: input multiplied by weights, then bias added.

**13. Why use batched matrix multiplication?** To perform the same matrix operation independently for multiple examples in a batch.

**14. Why is dot product important in attention?** It measures query-key compatibility and forms the attention score matrix.

---

# 20. Day 3 completion checklist

You are ready for Day 4 when you can:
- calculate a dot product manually;
- explain L1 and L2 norms;
- normalize a non-zero vector;
- explain cosine similarity and orthogonality;
- multiply compatible matrices and predict output shape;
- distinguish element-wise multiplication from matrix multiplication;
- explain broadcasting;
- use NumPy and PyTorch linear algebra functions;
- explain how a linear layer transforms features;
- describe why attention needs query-key dot products.

## Next lesson — Day 4

Day 4 covers probability and statistics: mean, median, variance, standard deviation, distributions, probability, conditional probability, Bayes' theorem and softmax. These concepts help us understand model scores, uncertainty and classification.


---

# 21. Guided classroom examples — from basic vectors to ML calculations

This section adds worked examples for the operations that you should be able to calculate without a library.

## 21.1 Vector addition, subtraction and scaling

Let:

    A = [2, 3]
    B = [4, 5]

Addition combines corresponding components:

    A + B = [2+4, 3+5] = [6, 8]

Subtraction subtracts corresponding components:

    A - B = [2-4, 3-5] = [-2, -2]

Scalar multiplication multiplies every component by the same number:

    3A = [3×2, 3×3] = [6, 9]

NumPy:

    import numpy as np

    A = np.array([2, 3])
    B = np.array([4, 5])

    print(A + B)  # [6 8]
    print(A - B)  # [-2 -2]
    print(3 * A)  # [6 9]

For these operations, corresponding vectors must have compatible shapes. These are element-wise operations, not matrix multiplication.

## 21.2 Element-wise multiplication is not a dot product

For A=[2,3] and B=[4,5]:

    A * B = [2×4, 3×5] = [8, 15]

    A · B = 2×4 + 3×5 = 23

The first result is a vector. The second result is one scalar. This distinction is used constantly in NumPy, PyTorch and neural-network code.

## 21.3 A complete dot-product trace

    a = [2, 3, 4]
    b = [5, 6, 7]

    result = 0
    for i in range(len(a)):
        result += a[i] * b[i]

Iteration trace:

| i | a[i] | b[i] | Product | Running total |
|---|---:|---:|---:|---:|
| 0 | 2 | 5 | 10 | 10 |
| 1 | 3 | 6 | 18 | 28 |
| 2 | 4 | 7 | 28 | 56 |

The final dot product is 56. The loop performs exactly the same mathematical operation as np.dot(a,b) or torch.dot(a,b) for 1D vectors.

## 21.4 Worked cosine-similarity example

Let:

    a = [1, 0]
    b = [0.8, 0.6]

First calculate the dot product:

    a · b = 1×0.8 + 0×0.6 = 0.8

Calculate the lengths:

    ||a|| = sqrt(1² + 0²) = 1
    ||b|| = sqrt(0.8² + 0.6²)
          = sqrt(0.64 + 0.36)
          = 1

Then:

    cosine(a,b) = 0.8 / (1×1) = 0.8

The vectors point in similar directions, but they are not identical. Cosine similarity is not a probability and does not automatically mean an 80% semantic match.

## 21.5 Matrix multiplication worked from first principles

Let:

    A = [[1, 2],
         [3, 4]]

    B = [[5, 6],
         [7, 8]]

The output C has shape (2,2). Each output cell is one row-column dot product.

    C[0,0] = [1,2] · [5,7] = 1×5 + 2×7 = 19
    C[0,1] = [1,2] · [6,8] = 1×6 + 2×8 = 22
    C[1,0] = [3,4] · [5,7] = 3×5 + 4×7 = 43
    C[1,1] = [3,4] · [6,8] = 3×6 + 4×8 = 50

Therefore:

    A @ B = [[19, 22],
             [43, 50]]

Think of matrix multiplication as many dot products arranged into an output matrix.

## 21.6 Neural-network calculation with every number shown

A dense neural-network layer computes:

    output = input @ weights + bias

Use one input with three features and two output neurons:

    input = [0.2, 0.5, 0.8]

    weights = [[0.1, 0.2],
               [0.3, 0.4],
               [0.5, 0.6]]

    bias = [0.1, 0.2]

First output neuron:

    0.2×0.1 + 0.5×0.3 + 0.8×0.5 + 0.1
    = 0.02 + 0.15 + 0.40 + 0.10
    = 0.67

Second output neuron:

    0.2×0.2 + 0.5×0.4 + 0.8×0.6 + 0.2
    = 0.04 + 0.20 + 0.48 + 0.20
    = 0.92

Final output:

    [0.67, 0.92]

Runnable NumPy code:

    import numpy as np

    x = np.array([0.2, 0.5, 0.8])
    W = np.array([[0.1, 0.2],
                  [0.3, 0.4],
                  [0.5, 0.6]])
    bias = np.array([0.1, 0.2])

    print(x @ W + bias)

Output:

    [0.67 0.92]

## 21.7 Shape reasoning before running code

Suppose:

    X.shape = (10, 3)
    W.shape = (3, 5)
    bias.shape = (5,)

The matrix product has shape (10,5). The bias of shape (5,) broadcasts across the 10 rows. So the final output shape is also (10,5).

Read shapes before reading the numerical values. In deep learning, shape reasoning is one of the fastest ways to detect an incorrect operation.

---

# 22. Extra practice — complete solutions

## Task 9 — Vector operations

Given A=[2,3] and B=[4,5], calculate A+B, A-B, 3A and A*B.

**Solution:**

    A+B = [6,8]
    A-B = [-2,-2]
    3A  = [6,9]
    A*B = [8,15]  # element-wise result

The dot product is a separate operation: A·B=23.

## Task 10 — Dot product

Calculate the dot product of [2,3,4] and [5,6,7].

**Solution:**

    2×5 + 3×6 + 4×7
    = 10 + 18 + 28
    = 56

## Task 11 — Matrix product

Calculate:

    [[1,2],
     [3,4]]
    @
    [[5,6],
     [7,8]]

**Solution:**

    [[19,22],
     [43,50]]

## Task 12 — Neural layer output

Use input [0.2,0.5,0.8], weights [[0.1,0.2],[0.3,0.4],[0.5,0.6]] and bias [0.1,0.2].

**Solution:** [0.67,0.92]. The full arithmetic is shown in Section 21.6.

## Task 13 — Shape prediction

A batch contains 8 examples with 4 features each. A linear layer has 6 output features. What is the output shape?

**Solution:**

    input shape   = (8,4)
    weight shape  = (4,6)
    output shape  = (8,6)

There are still 8 examples; each now has 6 output features.

---

# 23. Day 3 function selection guide

Use this short guide when deciding which operation to call:

| What you want to do | Recommended operation |
|---|---|
| Add corresponding vector values | NumPy/PyTorch + |
| Multiply corresponding values | NumPy/PyTorch * |
| Dot product of two 1D vectors | np.dot / torch.dot |
| Multiply matrices | @ / np.matmul / torch.matmul |
| Multiply batches of 2D matrices | torch.bmm or torch.matmul |
| Calculate Euclidean vector length | np.linalg.norm / torch.linalg.vector_norm |
| Normalize along a tensor dimension | torch.nn.functional.normalize |
| Compare vector directions | torch.nn.functional.cosine_similarity |
| Swap two matrix axes | .T or transpose |
| Reorder multiple tensor axes | permute |
| Solve Ax=b | np.linalg.solve / torch.linalg.solve |

Do not choose a function just because its name looks familiar. First identify the mathematical operation, then verify the expected input and output shapes.

## Day 3 final self-test

Without looking at the earlier sections, explain these in your own words:

1. Why does a dot product return one number?
2. Why does multiplying (2,3) by (3,4) produce (2,4)?
3. Why is A*B different from A@B?
4. Why does normalizing [3,4] produce [0.6,0.8]?
5. Why does a linear layer with 3 input features and 2 output features produce 2 values per example?
6. Why do Transformers compare query and key vectors using dot products?

If you can explain the reasoning, not just quote the formula, you have understood the important parts of Day 3.
