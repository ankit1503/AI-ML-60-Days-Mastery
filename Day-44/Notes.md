# Day 44 — SAM Variants: HQ-SAM and MobileSAM

**Study time:** 2–3 hours · **Level:** Beginner to interview-ready

## Learning outcomes
Understand the concepts, work through the equation, run the example, and explain the engineering trade-offs.

## 1. Core concepts
SAM variants target different quality/efficiency trade-offs. HQ-SAM adds mechanisms for higher-quality detail/boundaries while reusing much of SAM's design. MobileSAM aims to reduce image-encoder cost with a lightweight encoder while retaining promptable behavior. Compare checkpoint compatibility, accuracy, latency, memory, operators, and license.

## 2. Equation / worked example
Benchmark quality and end-to-end latency with same images, prompt protocol, hardware, preprocessing, precision, and warm-up policy.

## 3. Hands-on implementation
```python
metrics=['mask IoU/Dice','encoder latency','decoder latency','peak memory','model size','operator support']
print('\n'.join(metrics))
```

## 4. Practical exercises
1. Create a fair SAM-vs-variant benchmark plan
2. identify what HQ-SAM optimizes
3. list target-device constraints.

## 5. SAM / mobile engineering connection
For segmentation, keep preprocessing, coordinates, tensor layout, dtype, and postprocessing explicit. Validate against a trusted reference. For mobile, measure encoder/decoder latency, memory, and end-to-end response on target hardware. Record exact model, SDK, runtime, and device versions.

## 6. Interview questions and answers
**Q1. What does HQ-SAM target?**
Higher-detail, higher-quality masks.

**Q2. What is MobileSAM's goal?**
Reduce computation with a lightweight encoder.

**Q3. Are variants interchangeable?**
No, architecture/checkpoint contracts may differ.

**Q4. What is fair benchmarking?**
Same inputs, device, preprocessing, precision, and protocol.

**Q5. Why measure end-to-end latency?**
Runtime and postprocessing affect user experience.

**Q6. What is model size?**
Storage footprint of weights/assets.

**Q7. What is peak memory?**
Maximum execution memory use.

**Q8. Why check operator support?**
Unsupported ops can block conversion or cause fallback.

**Q9. Can smaller models be less accurate?**
Yes, efficiency may trade off with quality.

**Q10. How choose a variant?**
Measure quality, latency, memory, compatibility, and product needs.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can interpret the equation and tensor shapes.
- [ ] I ran or adapted the example.
- [ ] I completed the exercises.
- [ ] I can connect this topic to a segmentation/mobile pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
