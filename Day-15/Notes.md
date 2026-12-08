# Day 15 — Neural Network Architecture

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
A feed-forward neural network stacks layers of affine transformations and nonlinear activations. Width is units per layer; depth is number of layers. Input and output dimensions must match data and task. More capacity can model richer functions but may increase data and compute needs.

## 2. Worked example / key equation
For layer l: hˡ=φ(Wˡhˡ⁻¹+bˡ). If input dimension is 4 and hidden width 8, W has shape 8×4 and b has shape 8.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import torch
import torch.nn as nn
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
x = torch.randn(5, 4)
print(model(x).shape)  # [5, 2]
```

## 4. Practical exercises
1. Draw a 4→8→2 network
2. count parameters including biases
3. change output units for binary vs 5-class classification.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is a feed-forward network?**
Information flows from input toward output without recurrent loops.

**Q2. What is network depth?**
Number of layers or transformations.

**Q3. What is network width?**
Number of units in a layer.

**Q4. What does nn.Linear do?**
Applies y=xWᵀ+b.

**Q5. How count linear parameters?**
in_features×out_features + out_features.

**Q6. Why stack layers?**
To learn hierarchical nonlinear representations.

**Q7. What is an output head?**
Final layers tailored to the task.

**Q8. How many logits for K classes?**
Usually K logits.

**Q9. What is a hidden layer?**
A layer between input and output.

**Q10. Why can a larger network overfit?**
It has more capacity to fit training-specific patterns.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 16 in the roadmap.
