# Day 58 — Transformers, ViT, and SAM Interview

**Study time:** 2–3 hours · **Level:** Beginner to interview-ready

## Learning outcomes
Understand the concepts, work through the equation, run the example, and explain the engineering trade-offs.

## 1. Core concepts
Explain image patches, Q/K/V, scaled dot-product attention, heads, positional encoding, residual blocks, and SAM prompt-conditioned mask prediction. Discuss quadratic attention cost and embedding reuse. Be ready to reason about tensor dimensions.

## 2. Equation / worked example
Q∈R^(Lq×d), K∈R^(Lk×d), V∈R^(Lk×dv); output shape Lq×dv. Full attention pairwise interactions scale as L².

## 3. Hands-on implementation
```python
def patches(h,w,p): return (h//p)*(w//p)
print(patches(224,224,16))
```

## 4. Practical exercises
1. Whiteboard attention shapes
2. derive patch count
3. explain SAM module boundaries
4. describe embedding caching impact.

## 5. SAM / mobile engineering connection
For segmentation, keep preprocessing, coordinates, tensor layout, dtype, and postprocessing explicit. Validate against a trusted reference. For mobile, measure encoder/decoder latency, memory, and end-to-end response on target hardware. Record exact model, SDK, runtime, and device versions.

## 6. Interview questions and answers
**Q1. What is self-attention?**
Tokens combine other tokens' values using learned weights.

**Q2. Why scale QKᵀ?**
Stabilize score magnitudes.

**Q3. What is multi-head attention?**
Parallel attention in multiple learned subspaces.

**Q4. Why positional encoding?**
Provide token location/order.

**Q5. How ViT tokenizes images?**
Split into patches and project to embeddings.

**Q6. Why quadratic attention?**
Each query can interact with every key.

**Q7. What does SAM image encoder do?**
Produces spatial image embeddings.

**Q8. What does prompt encoder do?**
Embeds points/boxes/masks.

**Q9. What does mask decoder do?**
Combines image and prompt information to predict masks.

**Q10. Why cache embeddings?**
Avoid repeated image encoding for each prompt.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can interpret the equation and tensor shapes.
- [ ] I ran or adapted the example.
- [ ] I completed the exercises.
- [ ] I can connect this topic to a segmentation/mobile pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
