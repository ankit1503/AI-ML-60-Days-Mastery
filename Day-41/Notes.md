# Day 41 — SAM Inference Pipeline

**Study time:** 2–3 hours · **Level:** Beginner to interview-ready

## Learning outcomes
Understand the concepts, work through the equation, run the example, and explain the engineering trade-offs.

## 1. Core concepts
A reliable pipeline includes image decode, orientation, resize/pad, color conversion, normalization, encoder, prompt coordinate transform, prompt encoder, decoder, output resize/crop, thresholding, and rendering. Separate per-image work from per-prompt work; cache embeddings only while image and preprocessing remain unchanged.

## 2. Equation / worked example
T_total=T_decode+T_pre+T_encoder+T_prompt+T_decoder+T_post+T_render. Measure stages separately and include warm-up and synchronization policy.

## 3. Hands-on implementation
```python
import time
stages={}
def timed(name,fn):
 t=time.perf_counter(); out=fn(); stages[name]=(time.perf_counter()-t)*1000; return out
_ = timed('example',lambda:sum(range(10000)))
print(stages)
```

## 4. Practical exercises
1. Draw full inference sequence
2. compare first prompt vs repeated prompts
3. build a fixed-image/fixed-prompt regression test.

## 5. SAM / mobile engineering connection
For segmentation, keep preprocessing, coordinates, tensor layout, dtype, and postprocessing explicit. Validate against a trusted reference. For mobile, measure encoder/decoder latency, memory, and end-to-end response on target hardware. Record exact model, SDK, runtime, and device versions.

## 6. Interview questions and answers
**Q1. What is inference?**
Running a trained model to produce predictions.

**Q2. Why cache image embeddings?**
Avoid repeat encoder computation for same image.

**Q3. What is end-to-end latency?**
User-visible time from input to usable result.

**Q4. Why profile stages?**
Find the actual bottleneck.

**Q5. What is warm-up?**
Initial executions to initialize runtime/kernels.

**Q6. Why multiple runs?**
Latency varies with scheduling and thermal state.

**Q7. What is deterministic test input?**
Fixed input for repeatable comparison.

**Q8. What is reference implementation?**
Trusted output used for comparison.

**Q9. What should UI do during inference?**
Handle async work, cancellation, errors, and responsiveness.

**Q10. When invalidate embedding cache?**
When image or any encoder preprocessing changes.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can interpret the equation and tensor shapes.
- [ ] I ran or adapted the example.
- [ ] I completed the exercises.
- [ ] I can connect this topic to a segmentation/mobile pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
