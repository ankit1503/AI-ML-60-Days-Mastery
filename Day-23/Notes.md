# Day 23 — Image Preprocessing and Augmentation

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
Preprocessing includes resize/crop, color conversion, scaling, normalization, and layout conversion. Augmentation creates varied training samples using label-preserving transforms. For segmentation, geometric transforms must be applied identically to image and mask; categorical masks normally use nearest-neighbor interpolation.

## 2. Equation / worked example
Channel normalization: x'c=(xc−μc)/σc. Bilinear interpolation suits continuous image values; nearest-neighbor preserves discrete mask IDs.

## 3. Hands-on implementation
```python
import numpy as np
img=np.random.rand(128,128,3).astype('float32')
mean=np.array([.485,.456,.406]); std=np.array([.229,.224,.225])
norm=(img-mean)/std
print(norm.shape,norm.mean((0,1)))
```

## 4. Practical exercises
1. Implement resize and normalization
2. flip an image and mask together
3. show why bilinear interpolation can invent invalid mask labels.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What is preprocessing?**
Transforming raw input to the model's expected format.

**Q2. What is normalization?**
Scaling or centering values using defined statistics.

**Q3. Why use training-set statistics?**
Avoid leaking validation/test information.

**Q4. What is augmentation?**
Label-preserving variation applied during training.

**Q5. Why synchronize image and mask transforms?**
Their pixel locations must remain aligned.

**Q6. Why nearest interpolation for masks?**
It preserves categorical IDs.

**Q7. What is random crop?**
Selecting a random spatial window.

**Q8. Can augmentation change labels?**
Yes, so transforms must preserve or update labels.

**Q9. Why match deployment preprocessing?**
Mismatch can significantly degrade predictions.

**Q10. What is a preprocessing contract?**
Exact documented input transformation steps.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
