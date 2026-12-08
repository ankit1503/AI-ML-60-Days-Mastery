# Day 50 — Pruning, Distillation, and Operator Fusion

**Study time:** 2–3 hours · **Level:** Beginner to interview-ready

## Learning outcomes
Understand the concepts, work through the equation, run the example, and explain the engineering trade-offs.

## 1. Core concepts
Pruning removes weights or structures. Unstructured sparsity may not accelerate without sparse kernels; structured pruning removes channels/heads/blocks. Knowledge distillation trains a smaller student to mimic a teacher. Operator fusion combines ops to reduce memory traffic and launch overhead.

## 2. Equation / worked example
Distillation objective can combine task loss with KL divergence: L=Ltask+λT² KL(p_teacher^T||p_student^T).

## 3. Hands-on implementation
```python
import torch.nn as nn
m=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
print(sum(p.numel() for p in m.parameters()))
```

## 4. Practical exercises
1. Explain why zeroing weights may not reduce latency
2. sketch teacher/student training
3. identify Conv+BN+ReLU fusion.

## 5. SAM / mobile engineering connection
For segmentation, keep preprocessing, coordinates, tensor layout, dtype, and postprocessing explicit. Validate against a trusted reference. For mobile, measure encoder/decoder latency, memory, and end-to-end response on target hardware. Record exact model, SDK, runtime, and device versions.

## 6. Interview questions and answers
**Q1. What is pruning?**
Removing or zeroing model components.

**Q2. What is structured pruning?**
Removing whole channels, heads, or blocks.

**Q3. Why may unstructured sparsity not speed up?**
Kernels may not exploit sparse patterns.

**Q4. What is distillation?**
Training a student using teacher outputs/representations.

**Q5. What is teacher?**
Stronger model providing learning signals.

**Q6. What is student?**
Model trained to approximate teacher.

**Q7. What is operator fusion?**
Combining ops to reduce overhead.

**Q8. What is Conv-BN fusion?**
Folding batch-normalization into convolution.

**Q9. How measure compression?**
Quality, size, latency, memory, and energy.

**Q10. Why benchmark target hardware?**
Speed depends on runtime kernels and device.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can interpret the equation and tensor shapes.
- [ ] I ran or adapted the example.
- [ ] I completed the exercises.
- [ ] I can connect this topic to a segmentation/mobile pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
