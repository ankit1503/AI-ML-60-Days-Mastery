# Day 12 — Evaluation Metrics: Accuracy, Precision, Recall, F1, IoU

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
A confusion matrix counts true positives, false positives, true negatives, and false negatives. Accuracy measures total correctness; precision measures reliability of positive predictions; recall measures coverage of actual positives. F1 balances precision and recall. IoU measures overlap of predicted and target regions.

## 2. Worked example / key equation
Precision=TP/(TP+FP); Recall=TP/(TP+FN); F1=2PR/(P+R); IoU=|A∩B|/|A∪B|. Handle zero denominators explicitly.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
tp, fp, fn, tn = 80, 10, 20, 90
p = tp/(tp+fp); r = tp/(tp+fn)
f1 = 2*p*r/(p+r)
print(round(p,3), round(r,3), round(f1,3))
```

## 4. Practical exercises
1. Compute metrics from a confusion matrix
2. explain which metric matters for missed tumors vs false alarms
3. calculate IoU for two small binary masks.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is accuracy?**
Correct predictions divided by all predictions.

**Q2. What is precision?**
Fraction of predicted positives that are truly positive.

**Q3. What is recall?**
Fraction of actual positives correctly found.

**Q4. What is F1?**
Harmonic mean of precision and recall.

**Q5. What is a false positive?**
Negative example predicted positive.

**Q6. What is a false negative?**
Positive example predicted negative.

**Q7. What is IoU?**
Intersection area divided by union area.

**Q8. What is Dice?**
Twice intersection divided by total predicted plus target area.

**Q9. Why not rely only on accuracy?**
It can hide poor minority-class performance.

**Q10. Which metrics suit segmentation?**
IoU and Dice, often alongside pixel precision/recall.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 13 in the roadmap.
