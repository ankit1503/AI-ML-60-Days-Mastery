# Day 29 — Attention: Query, Key, and Value

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
Attention lets each query select and combine information from keys and values. Query represents what a token seeks; key represents what it offers for matching; value carries content to aggregate. Similarity scores become normalized weights. Vision tokens can represent patches or feature locations.

## 2. Equation / worked example
Attention(Q,K,V)=softmax(QKᵀ/√dk)V. Compute query-key similarity, normalize scores, then weighted-sum values.

## 3. Hands-on implementation
```python
import numpy as np
q=np.array([1.,0.]); K=np.array([[1.,0.],[0.,1.],[-1.,0.]])
V=np.array([[10.],[20.],[30.]])
s=q@K.T/np.sqrt(2); w=np.exp(s-s.max()); w/=w.sum()
print(w, (w@V).item())
```

## 4. Practical exercises
1. Calculate scores by hand
2. change a key and observe weights
3. explain why values are aggregated.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What is query?**
Vector describing information a token seeks.

**Q2. What is key?**
Vector used to measure compatibility with query.

**Q3. What is value?**
Content combined using attention weights.

**Q4. What is attention weight?**
Normalized contribution assigned to a value.

**Q5. Why softmax?**
Produces nonnegative weights summing to one.

**Q6. Why divide by sqrt(dk)?**
Controls score scale and softmax saturation.

**Q7. What does QK transpose produce?**
Pairwise query-key scores.

**Q8. What is self-attention?**
Q/K/V derive from same sequence.

**Q9. Can attention process images?**
Yes, patches/features can be tokens.

**Q10. What does attention output mean?**
Weighted combinations of value vectors.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
