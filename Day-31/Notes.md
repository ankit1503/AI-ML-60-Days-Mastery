# Day 31 — Self-Attention and Multi-Head Attention

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
Self-attention models interactions among tokens in one sequence. Multi-head attention projects into several subspaces, attends in parallel, concatenates results, then projects. Heads can learn different relationships. Full attention has quadratic token-count cost.

## 2. Equation / worked example
MultiHead=Concat(head1,…,headh)WO; head dimension is commonly dmodel/h.

## 3. Hands-on implementation
```python
import torch
import torch.nn as nn
m=nn.MultiheadAttention(32,4,batch_first=True)
x=torch.randn(2,10,32); y,w=m(x,x,x)
print(y.shape,w.shape)
```

## 4. Practical exercises
1. Run PyTorch MHA
2. inspect output/weight shapes
3. explain head dimension and cost.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What is self-attention?**
Q/K/V come from the same sequence.

**Q2. What is multi-head attention?**
Several attention operations in parallel subspaces.

**Q3. Why multiple heads?**
Capture different token relationships.

**Q4. What is head dimension?**
Feature width assigned to each head.

**Q5. Why concatenate heads?**
Combine their outputs.

**Q6. What is output projection?**
Learned transformation after concatenation.

**Q7. What is cross-attention?**
Queries attend to another source's keys/values.

**Q8. Do heads share projections?**
Standard MHA uses distinct learned projections.

**Q9. What is full-attention complexity?**
O(L²) pairwise token interactions.

**Q10. Why do small ViT patches cost more?**
They increase token count quadratically in attention.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
