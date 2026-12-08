# Day 37 — SAM Architecture Overview

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
SAM is promptable segmentation. It separates image encoding, prompt encoding, and mask decoding. Image embedding can be reused across prompts. The decoder predicts candidate mask logits and quality scores. The original SAM uses a ViT-based image encoder; variants may change components.

## 2. Equation / worked example
M,Q=fdecoder(Eimg(I),Eprompt(p)); M are candidate masks/logits and Q are quality estimates.

## 3. Hands-on implementation
```python
# Conceptual pseudocode
image_embedding=image_encoder(image)
prompt_embedding=prompt_encoder(points=points,boxes=boxes)
mask_logits,quality=mask_decoder(image_embedding,prompt_embedding)
```

## 4. Practical exercises
1. Explain all three modules
2. list prompt types
3. explain why image embeddings are cacheable.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What is segmentation?**
Predicting spatial regions or labels for pixels.

**Q2. What makes SAM promptable?**
User prompts guide which region to segment.

**Q3. What are main modules?**
Image encoder, prompt encoder, mask decoder.

**Q4. What does image encoder produce?**
Image embeddings.

**Q5. What does prompt encoder produce?**
Prompt embeddings.

**Q6. What does mask decoder produce?**
Mask logits and quality predictions.

**Q7. Why multiple masks?**
A prompt may be ambiguous.

**Q8. What is predicted IoU?**
A learned mask-quality estimate.

**Q9. What is zero-shot use?**
Applying a pretrained model without task-specific fine-tuning.

**Q10. What check before deployment?**
Checkpoint, preprocessing, shapes, ops, runtime, and license.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
