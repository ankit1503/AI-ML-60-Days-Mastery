# Day 35 — Attention Maps

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
Attention weights show how a query distributes weight over key positions in one head/layer. For ViT, patch-to-patch weights can be reshaped to a spatial grid. These are diagnostics, not complete causal explanations. Aggregating heads/layers can hide important differences.

## 2. Equation / worked example
For 196 patches, a row of 196 weights reshapes to 14×14. Class-token attention uses its query row and patch columns.

## 3. Hands-on implementation
```python
import torch
attn=torch.rand(1,4,197,197).softmax(-1)
heat=attn[0,:,0,1:].mean(0).reshape(14,14)
print(heat.shape)
```

## 4. Practical exercises
1. Extract attention weights
2. reshape to patch grid
3. compare one head with mean heads
4. state interpretability limits.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What is attention map?**
Visualization of weights between query and key positions.

**Q2. Why reshape ViT attention?**
Patch tokens correspond to a 2-D grid.

**Q3. What does one head show?**
One attention subspace's token weighting.

**Q4. Are attention weights full explanations?**
No; they are diagnostics, not causal proof.

**Q5. Why average heads?**
Summarizes but can hide differences.

**Q6. What is attention rollout?**
A method combining attention across layers.

**Q7. What does high weight mean?**
Query assigns greater normalized weight to that key's value.

**Q8. Does weight equal feature importance?**
Not necessarily.

**Q9. Why preserve patch order?**
Map tokens back to image locations.

**Q10. How help debugging?**
Reveal focus on padding or unexpected regions.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
