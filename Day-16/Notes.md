# Day 16 — Forward Propagation

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
Forward propagation computes predictions by passing inputs through each layer in order. Each layer transforms activations using parameters and functions. Tensor shapes should be checked at every boundary. In inference, gradients are usually disabled to save memory.

## 2. Worked example / key equation
For two layers: h=ReLU(W₁x+b₁); ŷ=W₂h+b₂. The output of one layer becomes the input to the next.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import torch
import torch.nn as nn
net = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 1))
x = torch.tensor([[1., 2., 3.]])
with torch.no_grad():
    y = net(x)
print(y.shape)
```

## 4. Practical exercises
1. Manually trace a 2-layer network with tiny weights
2. print intermediate tensor shapes
3. distinguish logits from probabilities.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is forward propagation?**
Computing model output from input through layers.

**Q2. What is an activation?**
Intermediate tensor produced by a layer or function.

**Q3. Why track tensor shapes?**
To ensure layer dimensions and operations are compatible.

**Q4. What is a logit?**
Raw score before probability conversion.

**Q5. When use softmax?**
To interpret multiclass logits as normalized probabilities.

**Q6. Why use no_grad in inference?**
It avoids recording operations for gradient computation.

**Q7. What is batch dimension?**
Dimension representing independent examples.

**Q8. What is model.eval()?**
Switches modules such as dropout and batch norm to evaluation behavior.

**Q9. Does eval() disable gradients?**
No; use no_grad or inference_mode separately.

**Q10. What is an activation map?**
Spatial or intermediate feature response from a network.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 17 in the roadmap.
