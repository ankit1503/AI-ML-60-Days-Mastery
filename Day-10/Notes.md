# Day 10 — Overfitting, Underfitting, Bias, and Variance

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
Underfitting means the model cannot capture training patterns; overfitting means it fits training specifics but generalizes poorly. Bias is error from restrictive assumptions; variance is sensitivity to the training sample. Diagnose using training and validation curves.

## 2. Worked example / key equation
A large train–validation gap suggests overfitting. High error on both suggests underfitting. More data, regularization, simpler models, augmentation, and early stopping can help depending on the cause.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
# Compare train and validation losses across epochs
train_loss = [0.9, 0.6, 0.35, 0.2, 0.1]
val_loss   = [1.0, 0.7, 0.5, 0.55, 0.8]
print('Best validation epoch:', min(range(len(val_loss)), key=val_loss.__getitem__) + 1)
```

## 4. Practical exercises
1. Sketch train/validation loss curves for underfit and overfit cases
2. propose two remedies for each
3. explain why a larger model can hurt on a small dataset.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is underfitting?**
Model too simple or poorly trained to capture patterns.

**Q2. What is overfitting?**
Model fits training data but performs poorly on unseen data.

**Q3. What is bias?**
Error from simplifying assumptions.

**Q4. What is variance?**
Sensitivity to changes in training data.

**Q5. How detect overfitting?**
Compare training and validation performance over time.

**Q6. What is regularization?**
Methods that discourage overly complex solutions.

**Q7. What is early stopping?**
Stop when validation performance stops improving.

**Q8. Does more data always help?**
Often helps generalization, but data quality and distribution matter.

**Q9. What is data augmentation?**
Label-preserving transformations that create varied training examples.

**Q10. What is the bias-variance trade-off?**
Balancing underfitting and sensitivity to sample variation.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 11 in the roadmap.
