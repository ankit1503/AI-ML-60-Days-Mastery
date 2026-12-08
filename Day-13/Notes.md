# Day 13 — Neurons and Perceptrons

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
A neuron computes a weighted sum of inputs plus bias, then applies an activation. A perceptron is a simple thresholding unit. Weights control input influence; bias shifts the decision boundary. A single linear neuron cannot represent every nonlinear relationship.

## 2. Worked example / key equation
z=wᵀx+b; a=φ(z). For x=[2,1], w=[0.5,−1], b=0.2, z=1−1+0.2=0.2.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import numpy as np
x = np.array([2., 1.]); w = np.array([0.5, -1.]); b = 0.2
z = w @ x + b
print(z)
```

## 4. Practical exercises
1. Calculate a neuron's output by hand
2. draw a 2-input perceptron
3. explain how changing bias moves a decision boundary.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What does a neuron compute?**
Weighted sum plus bias followed by an activation.

**Q2. What is a weight?**
A learned coefficient controlling input influence.

**Q3. What is bias?**
A learned additive offset.

**Q4. What is a perceptron?**
A simple thresholded linear classifier unit.

**Q5. What is a decision boundary?**
The input-space boundary separating predicted classes.

**Q6. Can one linear neuron solve XOR?**
No, XOR is not linearly separable.

**Q7. Why use activations?**
To introduce nonlinear transformations.

**Q8. What is a parameter?**
A learnable model value such as a weight or bias.

**Q9. What is a layer?**
A group of computational units operating together.

**Q10. What is a logit?**
A raw model score before probability normalization.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 14 in the roadmap.
