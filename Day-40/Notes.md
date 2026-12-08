# Day 40 — SAM Mask Decoder

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
Mask decoder combines image and prompt embeddings and uses attention-based interaction to generate candidate mask logits and quality predictions. Implementations may use transformer blocks, upsampling, and learned mask tokens. Output resolution may differ from original image and needs model-specific postprocessing.

## 2. Equation / worked example
Binary mask M(x,y)=1 if resized_logit(x,y)>τ. Resize/crop logits according to the checkpoint's documented postprocessing before thresholding.

## 3. Hands-on implementation
```python
import numpy as np
logits=np.array([[-2.,.2],[1.4,-.1]])
print((logits>0).astype(np.uint8))
```

## 4. Practical exercises
1. Draw decoder data flow
2. distinguish mask tokens/logits/quality score
3. inspect real checkpoint output shapes.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What does decoder combine?**
Image and prompt embeddings.

**Q2. What are mask tokens?**
Learned tokens used to generate mask candidates.

**Q3. What are mask logits?**
Raw per-pixel scores.

**Q4. Why upsample?**
Decoder resolution may be lower than original image.

**Q5. What is quality score?**
Model estimate of candidate mask quality.

**Q6. Why multiple candidates?**
Prompt ambiguity.

**Q7. What is postprocessing?**
Resize, crop, threshold, and format outputs.

**Q8. Should threshold occur before resize?**
Follow model contract; resizing logits before threshold is common.

**Q9. What can shape mismatch indicate?**
Wrong checkpoint, preprocessing, or layout.

**Q10. How optimize repeated prompts?**
Reuse image embeddings.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
