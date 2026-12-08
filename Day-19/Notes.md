# Day 19 — Regularization, Dropout, and Batch Normalization

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
Regularization discourages overly complex solutions. Weight decay penalizes large weights. Dropout randomly zeros activations during training and is disabled in evaluation. Batch normalization normalizes intermediate activations using batch statistics during training and running statistics at evaluation. These methods solve different problems.

## 2. Worked example / key equation
L_total=L_data+λ||θ||² is a common L2-regularized objective. Dropout with probability p retains each activation with probability 1−p, with scaling handled by the framework.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import torch
import torch.nn as nn
block = nn.Sequential(nn.Linear(16, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(p=0.2))
block.train(); a = block(torch.randn(8,16))
block.eval(); b = block(torch.randn(8,16))
print(a.shape, b.shape)
```

## 4. Practical exercises
1. Compare train/eval outputs with dropout
2. add weight decay to an optimizer
3. explain why batch size affects batch normalization.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is regularization?**
Techniques that improve generalization by constraining learning.

**Q2. What is L2 regularization?**
Penalty proportional to squared parameter magnitude.

**Q3. What is weight decay?**
A parameter shrinkage mechanism related to L2 regularization.

**Q4. What is dropout?**
Randomly zeroing activations during training.

**Q5. Is dropout active during evaluation?**
No, standard dropout is disabled in eval mode.

**Q6. What is batch normalization?**
Normalizes activations using batch and running statistics.

**Q7. Why call model.eval()?**
To switch dropout and batch norm to inference behavior.

**Q8. What is data augmentation?**
Transformations that increase training variability.

**Q9. What is early stopping?**
Stop based on validation performance.

**Q10. Can regularization cause underfitting?**
Yes, excessive regularization can restrict model capacity.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 20 in the roadmap.
