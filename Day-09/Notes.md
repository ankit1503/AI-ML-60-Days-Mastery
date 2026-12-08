# Day 09 — Regression and Classification

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
Regression predicts continuous values; classification predicts categories or class probabilities. A linear model computes a weighted sum plus bias. Logistic regression maps a score through sigmoid for binary classification. Baselines help determine whether complex models add value.

## 2. Worked example / key equation
Linear regression: ŷ=wᵀx+b. Binary logistic probability: p=σ(z)=1/(1+e^(−z)).

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
X = np.array([[1], [2], [3], [4]])
y = np.array([2, 4, 6, 8])
m = LinearRegression().fit(X, y)
print(m.predict([[5]]))
```

## 4. Practical exercises
1. Fit linear regression on a tiny dataset
2. fit logistic regression on a binary dataset
3. compare predictions with a simple baseline.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is regression?**
Predicting continuous numeric targets.

**Q2. What is classification?**
Predicting discrete categories.

**Q3. What is a linear model?**
A model using a weighted sum of input features plus bias.

**Q4. What is bias in a linear model?**
An additive intercept parameter.

**Q5. What does sigmoid do?**
Maps real values to probabilities between 0 and 1.

**Q6. What is a decision threshold?**
Cutoff used to convert probability into a class.

**Q7. What is a baseline?**
A simple reference model or heuristic.

**Q8. Why scale features?**
Some algorithms are sensitive to feature magnitude.

**Q9. What is multiclass classification?**
Predicting one of more than two classes.

**Q10. Can logistic regression be nonlinear?**
The decision boundary is linear in the provided feature space unless features are transformed.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 10 in the roadmap.
