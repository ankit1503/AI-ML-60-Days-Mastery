# Day 24 — Convolution and CNNs

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
A convolutional layer applies learnable filters over local neighborhoods. Stride controls movement; padding controls borders; filters mix input channels. CNNs build feature maps that learn edges, textures, parts, and higher-level patterns. Deep-learning libraries often implement cross-correlation under the name convolution.

## 2. Equation / worked example
Output size=floor((H+2P−K)/S)+1. A 3×3 kernel, stride 1, padding 1 preserves H and W.

## 3. Hands-on implementation
```python
import torch
import torch.nn as nn
conv=nn.Conv2d(3,16,3,stride=1,padding=1)
x=torch.randn(2,3,64,64)
print(conv(x).shape)
```

## 4. Practical exercises
1. Calculate output sizes
2. count Conv2d parameters
3. vary stride/padding
4. visualize an edge filter.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What is a kernel?**
A learnable filter applied to local input patches.

**Q2. What is a feature map?**
Activations produced by filters.

**Q3. What is stride?**
Number of pixels moved per filter step.

**Q4. What is padding?**
Added border values used by convolution.

**Q5. Why multiple output channels?**
Filters learn different feature detectors.

**Q6. What is receptive field?**
Input region affecting an output activation.

**Q7. What is pooling?**
Spatial aggregation/downsampling.

**Q8. Why CNNs suit images?**
Local connectivity and shared weights exploit spatial structure.

**Q9. What is 1×1 convolution?**
Per-location channel mixing.

**Q10. What does padding=1 do for 3×3 stride-1?**
Preserves spatial dimensions.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
