# Day 02 — Numbers, Vectors, Matrices, and Tensors

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
A scalar is one number; a vector is an ordered 1-D collection; a matrix is 2-D; a tensor generalizes arrays to any number of dimensions. Shape describes the size along each axis. A color image commonly has shape H×W×C; a batch may be N×C×H×W.

## 2. Worked example / key equation
For A with shape 2×3 and B with shape 3×4, AB is valid and has shape 2×4. The inner dimensions must match.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import numpy as np
x = np.array([1, 2, 3])
A = np.array([[1, 2, 3], [4, 5, 6]])
print(x.shape)  # (3,)
print(A.shape)  # (2, 3)
print(A.T.shape)  # (3, 2)
```

## 4. Practical exercises
1. Create a 3×3 matrix
2. inspect an RGB image tensor shape
3. predict the output shape of (8, 3, 224, 224) passed through a batch-preserving operation.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is a tensor?**
A multidimensional numerical array.

**Q2. What is a scalar?**
A single numeric value.

**Q3. Vector vs matrix?**
A vector is 1-D; a matrix is 2-D.

**Q4. What does shape mean?**
The size of each tensor dimension.

**Q5. What is an axis?**
A dimension along which an operation is performed.

**Q6. Why are tensor shapes important?**
Operations require compatible dimensions.

**Q7. What is transpose?**
Swapping matrix rows and columns.

**Q8. What is broadcasting?**
NumPy/PyTorch's rules for compatible elementwise shapes.

**Q9. What is a batch dimension?**
The axis representing multiple samples.

**Q10. What is channel-first layout?**
A common image layout N×C×H×W.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 03 in the roadmap.
