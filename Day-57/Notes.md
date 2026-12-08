# Day 57 — CNN, Segmentation, and Metrics Interview

**Study time:** 2–3 hours · **Level:** Beginner to interview-ready

## Learning outcomes
Understand the concepts, work through the equation, run the example, and explain the engineering trade-offs.

## 1. Core concepts
Explain convolution geometry, feature maps, receptive fields, encoder-decoder designs, skip connections, masks, IoU, Dice, and imbalance. Compare semantic and instance segmentation. Discuss boundary quality and why aggregate metrics can hide rare-class failures.

## 2. Equation / worked example
IoU=TP/(TP+FP+FN); Dice=2TP/(2TP+FP+FN). Dice=2IoU/(1+IoU) for identical binary sets.

## 3. Hands-on implementation
```python
def overlap(tp,fp,fn): return tp/(tp+fp+fn),2*tp/(2*tp+fp+fn)
print(overlap(80,10,20))
```

## 4. Practical exercises
1. Draw a U-Net-like encoder-decoder
2. explain skip connections
3. compute IoU/Dice
4. choose loss for small foreground objects.

## 5. SAM / mobile engineering connection
For segmentation, keep preprocessing, coordinates, tensor layout, dtype, and postprocessing explicit. Validate against a trusted reference. For mobile, measure encoder/decoder latency, memory, and end-to-end response on target hardware. Record exact model, SDK, runtime, and device versions.

## 6. Interview questions and answers
**Q1. What is receptive field?**
Input region affecting a feature.

**Q2. Why encoder-decoder?**
Encode context then recover spatial detail.

**Q3. What do skip connections provide?**
Fine spatial features to decoder.

**Q4. Semantic vs instance?**
Per-pixel class versus separate object identities.

**Q5. Why Dice loss?**
Directly rewards overlap.

**Q6. What is class imbalance?**
Unequal pixel counts across classes.

**Q7. What is boundary quality?**
Accuracy of predicted contours.

**Q8. What is IoU?**
Intersection divided by union.

**Q9. What is pixel confusion matrix?**
Pixel-level TP/FP/TN/FN counts.

**Q10. Why per-image metrics?**
Show variation hidden by global aggregation.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can interpret the equation and tensor shapes.
- [ ] I ran or adapted the example.
- [ ] I completed the exercises.
- [ ] I can connect this topic to a segmentation/mobile pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
