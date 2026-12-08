# Day 48 — ONNX Graphs and Runtime

**Study time:** 2–3 hours · **Level:** Beginner to interview-ready

## Learning outcomes
Understand the concepts, work through the equation, run the example, and explain the engineering trade-offs.

## 1. Core concepts
ONNX is an open format for model computation graphs. A graph contains nodes, tensors, initializers, and input/output metadata. Opset versions define operator semantics. ONNX Runtime executes compatible graphs through execution providers. Export success does not guarantee accelerator compatibility.

## 2. Equation / worked example
Nodes consume named tensors and produce outputs. Inspect model inputs/outputs, opset, operators, and compare runtime outputs to PyTorch.

## 3. Hands-on implementation
```python
# Example: pip install onnxruntime
# import onnxruntime as ort
# sess=ort.InferenceSession('model.onnx',providers=['CPUExecutionProvider'])
# print([(x.name,x.shape,x.type) for x in sess.get_inputs()])
print('Inspect graph inputs, outputs, opset and provider support')
```

## 4. Practical exercises
1. Export a small model
2. inspect names/shapes
3. run ONNX Runtime
4. compare output tolerance with PyTorch.

## 5. SAM / mobile engineering connection
For segmentation, keep preprocessing, coordinates, tensor layout, dtype, and postprocessing explicit. Validate against a trusted reference. For mobile, measure encoder/decoder latency, memory, and end-to-end response on target hardware. Record exact model, SDK, runtime, and device versions.

## 6. Interview questions and answers
**Q1. What is ONNX?**
Open format for exchanging computation graphs.

**Q2. What is opset?**
Versioned ONNX operator definitions.

**Q3. What is initializer?**
Stored tensor constant such as a weight.

**Q4. What is ONNX Runtime?**
Runtime that executes ONNX graphs.

**Q5. What is execution provider?**
Backend implementation such as CPU or accelerator.

**Q6. Does ONNX guarantee NPU compatibility?**
No, ops and provider support must be checked.

**Q7. What is graph optimization?**
Rewriting graph for more efficient execution.

**Q8. Why inspect input metadata?**
Supply correct names, shapes, and types.

**Q9. What is numerical parity?**
Outputs agree within accepted tolerance.

**Q10. What are dynamic shapes?**
Dimensions allowed to vary at runtime.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can interpret the equation and tensor shapes.
- [ ] I ran or adapted the example.
- [ ] I completed the exercises.
- [ ] I can connect this topic to a segmentation/mobile pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
