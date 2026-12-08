# Day 11 — Loss Functions and Gradient Descent

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
A loss function quantifies model error for a sample or batch. Training minimizes average loss. MSE penalizes squared regression errors; cross-entropy penalizes incorrect class probabilities. Gradient descent updates parameters using gradients; mini-batches estimate gradients efficiently.

## 2. Worked example / key equation
MSE=(1/N)Σ(ŷᵢ−yᵢ)². Update: θ←θ−η∇θL(θ), where η is learning rate.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import numpy as np
# One parameter w; predictions are w*x
x = np.array([1., 2., 3.]); y = np.array([2., 4., 6.])
w = 0.0; lr = 0.05
for _ in range(100):
    pred = w*x
    grad = (2/len(x))*np.sum((pred-y)*x)
    w -= lr*grad
print(round(w, 3))
```

## 4. Practical exercises
1. Implement MSE and its gradient
2. change learning rate
3. compare full-batch and mini-batch updates
4. explain why the loss must match the task.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is a loss function?**
A scalar objective measuring prediction error.

**Q2. What is MSE?**
Mean squared difference between predictions and targets.

**Q3. What is cross-entropy?**
A loss based on predicted probability assigned to the true class.

**Q4. What is gradient descent?**
Parameter updates in the negative gradient direction.

**Q5. What is batch gradient descent?**
Gradient computed using the full training set.

**Q6. What is SGD?**
Updates using one sample or a small mini-batch.

**Q7. Why mini-batches?**
Efficient hardware use and noisy but useful gradient estimates.

**Q8. What is an epoch?**
One complete pass over training samples.

**Q9. What is a learning rate schedule?**
A rule for changing learning rate during training.

**Q10. Can training loss decrease while validation loss increases?**
Yes; this often indicates overfitting.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 12 in the roadmap.
