# Day 55 — Machine Learning Interview Revision

**Study time:** 2–3 hours · **Level:** Beginner to interview-ready

## Learning outcomes
Understand the concepts, work through the equation, run the example, and explain the engineering trade-offs.

## 1. Core concepts
Revise problem framing, data splitting/leakage, model choice, bias/variance, optimization, regularization, and metrics. Strong answers include a concrete example, when a method is appropriate, and failure modes. Use PR-AUC/precision/recall for imbalanced classification when suitable; choose regression metrics based on error costs.

## 2. Equation / worked example
Precision=TP/(TP+FP); Recall=TP/(TP+FN); F1=2PR/(P+R). For segmentation also discuss IoU and Dice.

## 3. Hands-on implementation
```python
def metrics(tp,fp,fn):
 p=tp/(tp+fp); r=tp/(tp+fn); return p,r,2*p*r/(p+r)
print(metrics(90,10,30))
```

## 4. Practical exercises
1. Answer 20 ML questions aloud
2. explain leakage/stratification
3. select metrics for spam, fraud, and segmentation
4. diagnose curves.

## 5. SAM / mobile engineering connection
For segmentation, keep preprocessing, coordinates, tensor layout, dtype, and postprocessing explicit. Validate against a trusted reference. For mobile, measure encoder/decoder latency, memory, and end-to-end response on target hardware. Record exact model, SDK, runtime, and device versions.

## 6. Interview questions and answers
**Q1. What is leakage?**
Use of information unavailable at prediction time.

**Q2. Why validation data?**
Tune choices without using final test data.

**Q3. Bias vs variance?**
Restrictive assumptions versus sensitivity to training sample.

**Q4. When prioritize precision?**
When false positives are costly.

**Q5. When prioritize recall?**
When false negatives are costly.

**Q6. What is regularization?**
Constraint/penalty to improve generalization.

**Q7. What is cross-validation?**
Repeated train/validation splits to estimate stability.

**Q8. What is class weighting?**
Increasing loss contribution for selected classes.

**Q9. What is calibration?**
Agreement of predicted probabilities with observed frequencies.

**Q10. What is distribution shift?**
Deployment data differs from training data.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can interpret the equation and tensor shapes.
- [ ] I ran or adapted the example.
- [ ] I completed the exercises.
- [ ] I can connect this topic to a segmentation/mobile pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
