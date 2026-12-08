# Day 53 — Android Integration: JNI, C++, Java, Kotlin

**Study time:** 2–3 hours · **Level:** Beginner to interview-ready

## Learning outcomes
Understand the concepts, work through the equation, run the example, and explain the engineering trade-offs.

## 1. Core concepts
A common architecture exposes a Kotlin/Java API and calls native C++ through JNI. Keep loading/inference lifecycle-safe; define tensor shape/dtype/stride, memory ownership, threading, errors, and cancellation. Never block UI thread. Buffer lifetime and JNI references must be handled carefully.

## 2. Equation / worked example
Kotlin API→JNI→C++ wrapper→inference runtime→native output→Kotlin result. Direct ByteBuffer can reduce copies if ownership/lifetime are explicit.

## 3. Hands-on implementation
```python
// Kotlin-side API sketch
// interface Segmenter { suspend fun segment(image: Bitmap, points: List<PointF>): MaskResult }
// Native method may accept direct ByteBuffer, dimensions and prompt arrays.
print('Define color order, layout, dtype, stride, ownership and thread contract')
```

## 4. Practical exercises
1. Design Kotlin/C++ interface
2. specify buffer lifetime
3. explain return-mask strategy
4. plan threading/cancellation/error handling.

## 5. SAM / mobile engineering connection
For segmentation, keep preprocessing, coordinates, tensor layout, dtype, and postprocessing explicit. Validate against a trusted reference. For mobile, measure encoder/decoder latency, memory, and end-to-end response on target hardware. Record exact model, SDK, runtime, and device versions.

## 6. Interview questions and answers
**Q1. What is JNI?**
Java Native Interface between JVM and native code.

**Q2. Why use C++?**
Integrate native runtimes and optimize performance.

**Q3. What is JNI local reference?**
Reference scoped to native call.

**Q4. Why direct ByteBuffer?**
Can expose native memory with fewer copies.

**Q5. Why not infer on UI thread?**
It can block rendering and cause ANRs.

**Q6. What is buffer ownership?**
Clear rule for allocation and release.

**Q7. What is ABI compatibility?**
Binary interface compatibility across components.

**Q8. Why validate dimensions?**
Prevent invalid tensor interpretation and memory errors.

**Q9. How handle native errors?**
Return explicit status/results or safely throw mapped exceptions.

**Q10. What is thread affinity?**
Requirement to use an operation on a particular thread/context.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can interpret the equation and tensor shapes.
- [ ] I ran or adapted the example.
- [ ] I completed the exercises.
- [ ] I can connect this topic to a segmentation/mobile pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
