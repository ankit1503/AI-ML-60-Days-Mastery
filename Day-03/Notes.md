# Day 03 — Linear Algebra for Machine Learning

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
Vectors represent quantities with direction and magnitude. The dot product measures alignment and is used in linear layers and attention. Matrix multiplication composes linear transformations. Norms measure vector magnitude; orthogonality means dot product zero.

## 2. Worked example / key equation
For a=[1,2], b=[3,4], a·b = 1×3 + 2×4 = 11. Euclidean norm ||a||₂ = sqrt(1²+2²)=sqrt(5).

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import numpy as np
a = np.array([1., 2.])
b = np.array([3., 4.])
print(a @ b)       # 11.0
print(np.linalg.norm(a))
```

## 4. Practical exercises
1. Calculate a dot product by hand
2. multiply a 2×2 matrix by a vector
3. normalize a vector to unit length.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is a dot product?**
Sum of pairwise products of vector elements.

**Q2. Where is dot product used in ML?**
Linear layers, similarity, and attention scores.

**Q3. What is matrix multiplication?**
Composition of linear maps with compatible dimensions.

**Q4. What is a norm?**
A measure of vector magnitude.

**Q5. What is L2 norm?**
Square root of the sum of squared components.

**Q6. What is normalization?**
Rescaling values to a chosen scale or norm.

**Q7. What does orthogonal mean?**
Two vectors have zero dot product.

**Q8. What is an identity matrix?**
A matrix that leaves vectors unchanged.

**Q9. What is a transpose?**
Interchanging rows and columns.

**Q10. Why does attention use QK transpose?**
To compute pairwise query-key compatibility scores.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 04 in the roadmap.
