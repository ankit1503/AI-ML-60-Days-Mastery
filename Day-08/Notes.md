# Day 08 — Datasets, Features, Labels, and Data Splits

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
A dataset contains samples. Features are model inputs and labels are targets. Training data fits parameters; validation data guides model and hyperparameter choices; test data estimates final generalization. Data leakage occurs when information unavailable at prediction time enters training or evaluation.

## 2. Worked example / key equation
A common split is 70/15/15 or 80/10/10, but choose based on dataset size, grouping, and deployment distribution. Split before fitting preprocessing statistics.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
from sklearn.model_selection import train_test_split
X = list(range(100))
y = [v % 2 for v in X]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(len(X_train), len(X_test))
```

## 4. Practical exercises
1. Create train/validation/test splits
2. use stratification for imbalanced classes
3. describe a leakage scenario involving duplicate images or patient IDs.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is a sample?**
One example in a dataset.

**Q2. What is a feature?**
An input variable or representation.

**Q3. What is a label?**
The target value to predict.

**Q4. Why separate validation and test sets?**
Validation guides choices; test is reserved for final evaluation.

**Q5. What is data leakage?**
Unintended use of information that would not be available at prediction time.

**Q6. What is stratified splitting?**
Preserving class proportions across splits.

**Q7. When use group splitting?**
When related samples must not cross splits, such as frames from one video.

**Q8. Should normalization be fit before splitting?**
No; fit preprocessing on training data only.

**Q9. What is distribution shift?**
Difference between training and deployment data distributions.

**Q10. Why keep a test set untouched?**
To reduce optimistic bias in final performance estimates.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 09 in the roadmap.
