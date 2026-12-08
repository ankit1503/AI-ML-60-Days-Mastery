# Day 34 — Vision Transformer: Patches and Embeddings

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
ViT splits an image into fixed patches, flattens/projects each patch to an embedding, adds positional information, then processes tokens with Transformer blocks. Patch size controls token count and spatial granularity. Some models add a class token; dense prediction models preserve spatial tokens.

## 2. Equation / worked example
For image H×W and patch P×P, N=(H/P)(W/P). 224×224 with P=16 gives 196 patches.

## 3. Hands-on implementation
```python
import torch
import torch.nn as nn
patch=nn.Conv2d(3,64,16,16)
tokens=patch(torch.randn(1,3,224,224)).flatten(2).transpose(1,2)
print(tokens.shape)
```

## 4. Practical exercises
1. Calculate patch counts
2. implement patch embedding
3. compare patch size 8 vs 16 vs 32.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What is a ViT patch?**
Fixed-size image region converted to a token.

**Q2. What is patch embedding?**
Projection of flattened patch pixels into model dimension.

**Q3. How many 16×16 patches in 224×224?**
196.

**Q4. What happens with smaller patches?**
More tokens and finer spatial detail, higher compute.

**Q5. Why positional embeddings?**
Preserve patch location.

**Q6. What is class token?**
Learned token used for global classification in some ViTs.

**Q7. Can convolution implement patch embedding?**
Yes, using kernel=stride=patch size.

**Q8. What is sequence length?**
Number of patch and special tokens.

**Q9. Why full attention expensive?**
Pairwise interactions scale quadratically.

**Q10. Why preserve spatial tokens for segmentation?**
The output needs spatial correspondence.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
