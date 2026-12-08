# Day 49 — Quantization: FP32, FP16, INT8

**Study time:** 2–3 hours · **Level:** Beginner to interview-ready

## Learning outcomes
Understand the concepts, work through the equation, run the example, and explain the engineering trade-offs.

## 1. Core concepts
Quantization represents weights/activations with lower precision to reduce size and potentially improve speed/energy. FP16 uses fewer bits than FP32; INT8 maps real values to integers using scale/zero point. Post-training quantization follows training; QAT simulates quantization during training. Accuracy depends on model and calibration data.

## 2. Equation / worked example
Affine quantization: x_real≈scale×(x_int−zero_point). Per-channel weight scales can preserve accuracy better than one global scale.

## 3. Hands-on implementation
```python
import numpy as np
x=np.array([-1.,-.5,0,.5,1.]); scale=1/127
q=np.clip(np.round(x/scale),-127,127).astype(np.int8)
print(q,q.astype(np.float32)*scale)
```

## 4. Practical exercises
1. Quantize a tensor
2. calculate error
3. compare output quality
4. design representative calibration images.

## 5. SAM / mobile engineering connection
For segmentation, keep preprocessing, coordinates, tensor layout, dtype, and postprocessing explicit. Validate against a trusted reference. For mobile, measure encoder/decoder latency, memory, and end-to-end response on target hardware. Record exact model, SDK, runtime, and device versions.

## 6. Interview questions and answers
**Q1. What is quantization?**
Representing values with reduced precision.

**Q2. Why quantize?**
Reduce storage, bandwidth, latency, or energy.

**Q3. What is FP16?**
16-bit floating-point.

**Q4. What is INT8?**
8-bit integer representation.

**Q5. What is scale?**
Factor mapping quantized steps to real values.

**Q6. What is zero point?**
Integer representing real zero.

**Q7. What is calibration?**
Estimating ranges from representative data.

**Q8. PTQ vs QAT?**
Quantize after training versus simulate during training.

**Q9. What is per-channel quantization?**
Different scale per weight channel.

**Q10. Why validate mask quality after quantization?**
Numeric shifts can change thresholded boundaries.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can interpret the equation and tensor shapes.
- [ ] I ran or adapted the example.
- [ ] I completed the exercises.
- [ ] I can connect this topic to a segmentation/mobile pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
