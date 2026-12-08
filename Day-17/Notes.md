# Day 17 — Backpropagation and the Chain Rule

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
Backpropagation efficiently computes gradients of loss with respect to parameters by applying the chain rule from output toward earlier layers. Autograd systems build a computation graph and accumulate gradients. Gradients are derivatives, not parameter updates themselves.

## 2. Worked example / key equation
If y=f(g(x)), dy/dx=(df/dg)(dg/dx). For a scalar loss L, backprop computes ∂L/∂θ for each parameter θ.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import torch
w = torch.tensor(3.0, requires_grad=True)
loss = (w - 5)**2
loss.backward()
print(w.grad.item())  # -4.0
```

## 4. Practical exercises
1. Derive gradient of (w−5)²
2. run backward twice and observe accumulation
3. zero gradients and explain why.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is backpropagation?**
Chain-rule-based computation of loss gradients through a network.

**Q2. What is autograd?**
Automatic differentiation provided by frameworks.

**Q3. What does requires_grad=True mean?**
Track operations to compute gradients for the tensor.

**Q4. What does backward() do?**
Computes gradients and accumulates them in .grad.

**Q5. Why zero gradients?**
Gradients accumulate by default in PyTorch.

**Q6. Are gradients the same as updates?**
No; an optimizer uses gradients to update parameters.

**Q7. What is computational graph?**
Representation of operations and dependencies.

**Q8. What is vanishing gradient?**
Gradients become very small through layers.

**Q9. What is exploding gradient?**
Gradients become excessively large.

**Q10. How can clipping help?**
It limits gradient magnitude to stabilize updates.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 18 in the roadmap.
