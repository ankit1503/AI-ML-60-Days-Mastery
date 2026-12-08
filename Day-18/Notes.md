# Day 18 — Optimizers: SGD, Momentum, and Adam

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
An optimizer converts gradients into parameter updates. SGD uses the current gradient. Momentum accumulates a moving direction to reduce oscillation. Adam adapts per-parameter step sizes using moving averages of gradients and squared gradients. Learning rate remains a crucial hyperparameter.

## 2. Worked example / key equation
SGD: θ←θ−ηg. Momentum: v←βv+g; θ←θ−ηv. Adam maintains first and second moments with bias correction.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import torch
p = torch.nn.Parameter(torch.tensor(0.0))
opt = torch.optim.Adam([p], lr=0.1)
for _ in range(20):
    opt.zero_grad()
    loss = (p - 3)**2
    loss.backward()
    opt.step()
print(round(p.item(), 2))
```

## 4. Practical exercises
1. Train the same scalar objective with SGD and Adam
2. compare convergence for several learning rates
3. log loss per step.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is an optimizer?**
Algorithm that updates model parameters using gradients.

**Q2. What is SGD?**
Gradient-based update using current batch gradient.

**Q3. What is momentum?**
A running direction that smooths updates.

**Q4. What is Adam?**
Adaptive optimizer using moving averages of gradients and squared gradients.

**Q5. Does Adam eliminate learning-rate tuning?**
No, learning rate still matters.

**Q6. What is weight decay?**
Parameter regularization that discourages large weights.

**Q7. What does zero_grad do?**
Clears accumulated gradients.

**Q8. When call optimizer.step()?**
After gradients have been computed.

**Q9. What is learning-rate warmup?**
Gradually increasing learning rate early in training.

**Q10. Why use a scheduler?**
To adjust learning rate over training.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 19 in the roadmap.
