# Day 38 — SAM Image Encoder

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
The image encoder is often the most expensive stage. Original SAM uses a ViT-based backbone and produces spatial image embeddings. Preprocessing, resize/pad, normalization, and positional encoding are part of its input contract. Exact channels and spatial dimensions are checkpoint-specific.

## 2. Equation / worked example
Feature memory≈N×C×H×W×bytes_per_element. For float32, each element uses 4 bytes; for float16, 2 bytes.

## 3. Hands-on implementation
```python
import torch
emb=torch.randn(1,256,64,64)
print(emb.numel()*emb.element_size()/1024**2,'MiB')
```

## 4. Practical exercises
1. Record the real checkpoint's input and embedding shapes
2. estimate memory
3. profile encoder latency on target hardware.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What is image encoder role?**
Convert pixels into reusable visual embeddings.

**Q2. Why computationally expensive?**
Processes the full image through a backbone.

**Q3. What is spatial embedding?**
Feature tensor retaining image-location structure.

**Q4. Why match preprocessing?**
Input distribution affects output features.

**Q5. Why pad?**
Preserve aspect ratio or satisfy fixed input size.

**Q6. What is embedding grid?**
Spatial arrangement of feature vectors.

**Q7. Can embeddings be reused?**
Yes for multiple prompts on same image.

**Q8. What affects embedding memory?**
Batch, channels, spatial dimensions, and dtype.

**Q9. Why verify checkpoint config?**
Variants can use different tensor contracts.

**Q10. What should be profiled?**
Encoder often dominates but measure the whole pipeline.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
