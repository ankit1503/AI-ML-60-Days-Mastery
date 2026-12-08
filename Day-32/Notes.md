# Day 32 — Positional Encoding

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
Self-attention alone does not encode token order. Positional information can be added to embeddings or represented through relative-position mechanisms. Absolute encodings identify positions; relative encodings represent offsets. ViT uses positional information for spatial patch locations.

## 2. Equation / worked example
Sinusoidal PE(pos,2i)=sin(pos/10000^(2i/d)); PE(pos,2i+1)=cos(pos/10000^(2i/d)). Learned embeddings are also common.

## 3. Hands-on implementation
```python
import numpy as np
pos=np.arange(4)[:,None]; dim=np.arange(8)[None,:]
a=pos/(10000**(2*(dim//2)/8))
pe=np.where(dim%2==0,np.sin(a),np.cos(a))
print(pe.shape)
```

## 4. Practical exercises
1. Compute a tiny positional matrix
2. explain what is lost if patch positions are discarded
3. compare absolute and relative encodings.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. Why positional information?**
Attention does not inherently encode sequence order.

**Q2. What is absolute encoding?**
Representation tied to a position index.

**Q3. What is relative encoding?**
Representation of offsets between positions.

**Q4. What are sinusoidal encodings?**
Fixed sine/cosine functions at different frequencies.

**Q5. Can embeddings be learned?**
Yes, positional vectors may be parameters.

**Q6. How used in ViT?**
Associate patch tokens with image locations.

**Q7. What is permutation equivariance?**
Permuting inputs permutes outputs correspondingly.

**Q8. Why 2-D positions?**
Images have row and column coordinates.

**Q9. What if resolution changes?**
Position embeddings may need interpolation or adaptation.

**Q10. Do positions describe image appearance?**
No, they describe location/order.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
