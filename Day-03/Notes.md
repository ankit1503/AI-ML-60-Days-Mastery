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
