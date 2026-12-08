# Day 20 — PyTorch Tensors, Autograd, and nn.Module

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
PyTorch tensors store typed data on CPU or accelerators. Autograd tracks operations for gradient computation. nn.Module organizes parameters and submodules. Device placement must be consistent. Use Dataset and DataLoader to batch and shuffle training examples.

## 2. Worked example / key equation
A tensor's shape, dtype, and device are core properties. A Linear layer with input size d and output size k has weight shape (k,d) and bias shape (k,).

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import torch
import torch.nn as nn
class TinyNet(nn.Module):
    def __init__(self):
        super().__init__(); self.fc = nn.Linear(3, 1)
    def forward(self, x): return self.fc(x)
model = TinyNet()
x = torch.randn(4, 3)
print(model(x).shape)
print(sum(p.numel() for p in model.parameters()))
```

## 4. Practical exercises
1. Create tensors with different dtypes
2. move a model and input to the same device
3. implement a custom nn.Module
4. inspect parameters.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is a PyTorch tensor?**
Multidimensional typed array supporting CPU/GPU operations.

**Q2. What is autograd?**
Automatic differentiation engine.

**Q3. What is nn.Module?**
Base class for neural-network modules.

**Q4. Why define forward?**
It describes computation from inputs to outputs.

**Q5. What is a parameter?**
A tensor registered as a learnable module value.

**Q6. What is state_dict?**
Mapping of parameter and buffer names to tensors.

**Q7. What is DataLoader?**
Utility for batching and iterating over datasets.

**Q8. Why move tensors to a device?**
To run operations on CPU, GPU, or another supported backend.

**Q9. What is inference_mode?**
Context that disables autograd overhead for inference.

**Q10. How count model parameters?**
Sum numel() over parameter tensors.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 21 in the roadmap.
