# Day 36 — Transformers in Vision and SAM

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
Vision Transformers treat image regions as tokens and use attention for contextual representations. SAM's image encoder creates image embeddings; prompt encoder represents points/boxes/masks; mask decoder combines prompt and image information to produce masks and quality estimates. Exact tensor dimensions depend on variant/checkpoint.

## 2. Equation / worked example
Conceptual: I→Eimg(I); p→Eprompt(p); M,Q=fdecoder(Eimg,Eprompt). M are mask logits; Q are predicted quality scores.

## 3. Hands-on implementation
```python
image_tokens=256*64
prompt_tokens=4
print('image tokens',image_tokens,'prompt tokens',prompt_tokens)
```

## 4. Practical exercises
1. Draw SAM data flow
2. explain why embeddings can be cached for repeated prompts
3. identify each module's input/output.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. Why use Transformers in vision?**
Model long-range relationships between image tokens.

**Q2. What is image embedding?**
Learned representation of image content.

**Q3. What is prompt encoder?**
Converts user guidance into model embeddings.

**Q4. What does mask decoder do?**
Combines image and prompt information to predict masks.

**Q5. Why cache image embeddings?**
Avoid recomputing encoder for unchanged image.

**Q6. What is promptable segmentation?**
Segmentation guided by points, boxes, or masks.

**Q7. What are mask logits?**
Raw per-pixel scores before thresholding.

**Q8. What is predicted IoU?**
Model-estimated mask quality.

**Q9. Why distinguish SAM variants?**
Architectures and efficiency/quality trade-offs differ.

**Q10. What should mobile profile?**
Encoder, decoder, preprocessing, postprocessing, memory, and end-to-end latency.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
