# Day 22 — Images as Tensors

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
Images are grids of pixel values. Grayscale has one channel; RGB has three. Common layouts are HWC, CHW, NHWC, and NCHW. OpenCV commonly loads BGR; PIL commonly uses RGB. Inputs may be uint8 [0,255] or float [0,1].

## 2. Equation / worked example
A 224×224 RGB image is (224,224,3) in HWC, (3,224,224) in CHW, and a batch of 8 is (8,3,224,224).

## 3. Hands-on implementation
```python
import numpy as np
img=np.zeros((224,224,3),dtype=np.uint8)
chw=img.transpose(2,0,1)
print(img.shape,chw.shape,chw.astype(np.float32).max())
```

## 4. Practical exercises
1. Inspect an image shape/dtype
2. convert HWC to CHW
3. explain RGB/BGR mismatch
4. add a batch axis.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. Why is an image a tensor?**
It is a multidimensional grid of pixel values.

**Q2. What is a channel?**
A component such as red, green, or blue.

**Q3. RGB vs BGR?**
The order of color channels differs.

**Q4. What is HWC?**
Height-width-channel layout.

**Q5. What is NCHW?**
Batch-channel-height-width layout.

**Q6. Why normalize pixels?**
Match the model's expected input scale.

**Q7. What is uint8?**
An 8-bit unsigned integer, often 0–255.

**Q8. Why does channel order matter?**
Incorrect order changes the color meaning of input values.

**Q9. What is a batch axis?**
Dimension indexing multiple samples.

**Q10. What belongs in a preprocessing contract?**
Color order, layout, dtype, range, resize, and normalization.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
