# Day 07 — Supervised, Unsupervised, and Reinforcement Learning

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
Supervised learning uses labeled input-target pairs. Unsupervised learning discovers structure without explicit target labels. Reinforcement learning trains an agent through actions and rewards. Choose the paradigm based on the available feedback and objective.

## 2. Worked example / key equation
Supervised objective: learn fθ(x)≈y by minimizing average loss (1/N)ΣL(fθ(xᵢ),yᵢ).

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
# A tiny supervised dataset
X = [[0], [1], [2], [3]]
y = [0, 2, 4, 6]  # target relationship y=2x
# A model should learn the mapping from examples.
```

## 4. Practical exercises
1. For spam detection, customer grouping, and game-playing, identify the learning paradigm and explain what feedback is available.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is supervised learning?**
Learning from labeled input-target examples.

**Q2. What is classification?**
Predicting a discrete class.

**Q3. What is regression?**
Predicting a continuous value.

**Q4. What is unsupervised learning?**
Finding structure without supplied target labels.

**Q5. Give an unsupervised example.**
Customer clustering or dimensionality reduction.

**Q6. What is reinforcement learning?**
Learning actions through reward feedback.

**Q7. What is an agent?**
The learner that takes actions in an environment.

**Q8. What is a reward?**
Scalar feedback describing an outcome.

**Q9. Can a problem use multiple paradigms?**
Yes, for example self-supervised pretraining followed by supervised fine-tuning.

**Q10. Which paradigm fits labeled segmentation masks?**
Supervised learning.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 08 in the roadmap.
