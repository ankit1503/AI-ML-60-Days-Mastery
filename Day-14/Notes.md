# Day 14 — Activation Functions: ReLU, Sigmoid, Tanh, Softmax

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
Activations introduce nonlinear behavior. ReLU=max(0,x) is common in hidden layers. Sigmoid maps to (0,1), often for binary probabilities. Tanh maps to (−1,1). Softmax converts class logits into a probability distribution. Saturating activations can have small gradients at extremes.

## 2. Worked example / key equation
σ(x)=1/(1+e^(−x)); ReLU(x)=max(0,x); softmax(zᵢ)=eᶻⁱ/Σⱼeᶻʲ. Subtract max(logits) before exponentiating for numerical stability.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import numpy as np
z = np.array([2.0, 1.0, 0.1])
e = np.exp(z - z.max())
print(e / e.sum())
print(np.maximum(0, z))
```

## 4. Practical exercises
1. Plot ReLU and sigmoid
2. compute softmax for three logits
3. explain why softmax outputs sum to one.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. Why are activations needed?**
They add nonlinearity to neural networks.

**Q2. What is ReLU?**
max(0,x), a piecewise-linear activation.

**Q3. What is sigmoid range?**
Strictly between 0 and 1.

**Q4. Where is sigmoid used?**
Binary probability outputs and gates.

**Q5. What is tanh range?**
Between −1 and 1.

**Q6. What does softmax do?**
Converts logits into normalized class probabilities.

**Q7. Do softmax outputs sum to one?**
Yes, up to floating-point precision.

**Q8. What is saturation?**
Output changes very little for large-magnitude inputs.

**Q9. Why is ReLU popular?**
Simple computation and gradients for positive inputs.

**Q10. Why subtract max before softmax?**
Numerical stability without changing probabilities.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 15 in the roadmap.
