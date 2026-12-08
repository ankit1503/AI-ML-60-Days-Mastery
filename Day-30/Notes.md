# Day 30 — Scaled Dot-Product Attention

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
Compute QKᵀ, divide by √dk, apply softmax, then multiply by V. Q is Lq×dk, K is Lk×dk, V is Lk×dv; output is Lq×dv. Masks prevent attention to padding or future positions.

## 2. Equation / worked example
S=QKᵀ/√dk; A=softmax(S+M); O=AV. Disallowed positions receive a very negative score before softmax.

## 3. Hands-on implementation
```python
import torch, math
Q=torch.tensor([[1.,0.],[0.,1.]])
K=Q.clone(); V=torch.tensor([[2.,0.],[0.,3.]])
weights=(Q@K.T/math.sqrt(2)).softmax(-1)
print(weights@V)
```

## 4. Practical exercises
1. Implement 2-token attention
2. inspect shapes
3. apply a mask and verify blocked positions receive near-zero weight.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What are Q/K/V shapes?**
Sequence length by feature dimension.

**Q2. Why scale scores?**
Controls dot-product magnitude.

**Q3. What does softmax axis mean?**
Normalize across keys for each query.

**Q4. What is attention mask?**
Constraint on allowed query-key connections.

**Q5. What is causal attention?**
Each position sees only current and earlier positions.

**Q6. What is padding mask?**
Blocks padded tokens.

**Q7. What is attention matrix?**
Weights connecting query and key positions.

**Q8. What is output shape?**
Query length by value dimension.

**Q9. What if mask is wrong?**
Invalid tokens may be attended or valid context blocked.

**Q10. What is numerical stability?**
Avoiding overflow and underflow.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
