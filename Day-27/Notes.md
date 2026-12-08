# Day 27 — Masks, Bounding Boxes, IoU, and Dice

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
A binary mask marks foreground pixels; a multiclass mask stores class IDs. Thresholding logits creates binary decisions. IoU and Dice measure overlap; Dice is equivalent to F1 for binary sets. Evaluate per image/class when imbalance matters.

## 2. Equation / worked example
IoU=TP/(TP+FP+FN). Dice=2TP/(2TP+FP+FN)=2IoU/(1+IoU).

## 3. Hands-on implementation
```python
import numpy as np
p=np.array([1,1,0,1,0,0]); g=np.array([1,0,0,1,1,0])
tp=((p==1)&(g==1)).sum(); fp=((p==1)&(g==0)).sum(); fn=((p==0)&(g==1)).sum()
print(tp/(tp+fp+fn),2*tp/(2*tp+fp+fn))
```

## 4. Practical exercises
1. Compute IoU/Dice
2. test empty masks
3. compare pixel accuracy with overlap on a tiny object.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What is a binary mask?**
Foreground/background spatial map.

**Q2. What are logits?**
Raw scores before probability conversion or thresholding.

**Q3. How create binary mask?**
Apply a threshold to scores/logits.

**Q4. What is IoU?**
Intersection divided by union.

**Q5. What is Dice?**
Twice intersection divided by total set sizes.

**Q6. Dice and F1 relation?**
They are equivalent for binary sets.

**Q7. What is false-positive pixel?**
Predicted foreground where target is background.

**Q8. What is false-negative pixel?**
Target foreground missed by prediction.

**Q9. Why handle empty masks?**
Denominators can be zero.

**Q10. Why report per-class metrics?**
Aggregate scores can hide rare-class failures.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
