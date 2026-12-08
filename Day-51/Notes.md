# Day 51 — CPU, GPU, NPU, and Inference Runtimes

**Study time:** 2–3 hours · **Level:** Beginner to interview-ready

## Learning outcomes
Understand the concepts, work through the equation, run the example, and explain the engineering trade-offs.

## 1. Core concepts
CPUs offer flexible general-purpose execution; GPUs provide parallel throughput; NPUs specialize in tensor workloads. A runtime maps graph ops to backends and may partition or fall back to CPU. Accelerator presence does not mean every op is supported. Include transfers and synchronization in measurements.

## 2. Equation / worked example
End-to-end time includes host preprocessing, copies, accelerator execution, synchronization, postprocessing, and rendering. Amdahl's law limits total speedup by unaccelerated work.

## 3. Hands-on implementation
```python
serial=.3; accelerated_speedup=5
print(1/(serial+(1-serial)/accelerated_speedup))
```

## 4. Practical exercises
1. Draw CPU/GPU/NPU execution flow
2. identify transfer costs
3. explain graph partitioning/fallback
4. compare cold and warm latency.

## 5. SAM / mobile engineering connection
For segmentation, keep preprocessing, coordinates, tensor layout, dtype, and postprocessing explicit. Validate against a trusted reference. For mobile, measure encoder/decoder latency, memory, and end-to-end response on target hardware. Record exact model, SDK, runtime, and device versions.

## 6. Interview questions and answers
**Q1. What is CPU?**
Flexible general-purpose processor.

**Q2. What is GPU?**
Parallel processor for throughput-heavy workloads.

**Q3. What is NPU?**
Specialized neural-network accelerator.

**Q4. What is inference runtime?**
Software executing a model graph.

**Q5. What is graph partitioning?**
Assigning graph subgraphs to different backends.

**Q6. What is fallback?**
Running unsupported operations on another backend.

**Q7. Why can transfers dominate?**
Moving tensors between host and accelerator costs time.

**Q8. What is warm-up?**
Initial execution initializing runtime/kernels.

**Q9. What is Amdahl's law?**
Overall speedup is limited by unaccelerated fraction.

**Q10. Why profile real devices?**
Drivers, hardware, and thermal state affect results.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can interpret the equation and tensor shapes.
- [ ] I ran or adapted the example.
- [ ] I completed the exercises.
- [ ] I can connect this topic to a segmentation/mobile pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
