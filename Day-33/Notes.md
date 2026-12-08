# Day 33 — Transformer Encoder and Decoder

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
A Transformer layer commonly contains multi-head attention, residual connections, layer normalization, and a feed-forward network. Encoder attention is usually bidirectional. Decoder self-attention may be causal and may use cross-attention to encoder outputs. Exact pre/post-norm ordering varies.

## 2. Equation / worked example
Pre-norm block: x←x+Attention(LN(x)); x←x+MLP(LN(x)).

## 3. Hands-on implementation
```python
import torch
import torch.nn as nn
layer=nn.TransformerEncoderLayer(32,4,batch_first=True)
enc=nn.TransformerEncoder(layer,2)
print(enc(torch.randn(2,12,32)).shape)
```

## 4. Practical exercises
1. Draw an encoder block
2. label attention/residual/norm/MLP
3. explain causal masking.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What is a Transformer?**
Architecture built around attention and feed-forward blocks.

**Q2. What does encoder do?**
Builds contextual input representations.

**Q3. What does decoder do?**
Produces outputs, often autoregressively.

**Q4. What is residual connection?**
Adds block input to transformed output.

**Q5. Why layer normalization?**
Stabilizes activation scales.

**Q6. What is Transformer MLP?**
Per-token feed-forward network.

**Q7. What is causal mask?**
Prevents attending to future positions.

**Q8. What is cross-attention?**
Decoder queries attend to encoder outputs.

**Q9. What is pre-norm?**
Normalize before the sublayer.

**Q10. Do all vision Transformers use decoder?**
No; many use encoder-only stacks.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
