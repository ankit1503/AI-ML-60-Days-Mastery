# Day 26 — Semantic, Instance, and Panoptic Segmentation

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
Semantic segmentation assigns a class to every pixel; same-class objects share a label. Instance segmentation gives each object a separate mask/identity. Panoptic segmentation combines thing instances (people/cars) and stuff regions (sky/road).

## 2. Equation / worked example
Semantic mask: H×W class IDs. Instance output: collection of masks, classes, scores, and instance IDs. Panoptic output associates pixels with class and, for things, instance identity.

## 3. Hands-on implementation
```python
import numpy as np
semantic=np.zeros((4,4),np.uint8); semantic[1:3,1:3]=1
instances=np.zeros((4,4),np.int32); instances[1:2,1:3]=7; instances[2,1:3]=8
print(np.unique(semantic),np.unique(instances))
```

## 4. Practical exercises
1. Make two adjacent cars share a semantic class but have distinct instance IDs
2. explain thing vs stuff
3. draw panoptic output.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What is semantic segmentation?**
Per-pixel class assignment.

**Q2. What is instance segmentation?**
Separate masks for individual objects.

**Q3. What is panoptic segmentation?**
Unified per-pixel semantic and instance labeling.

**Q4. What are stuff classes?**
Amorphous regions such as sky or road.

**Q5. What are thing classes?**
Countable objects such as cars or people.

**Q6. Can semantic masks distinguish adjacent cars?**
Not by instance identity alone.

**Q7. What is a mask?**
Spatial map of region membership or values.

**Q8. What is class ID?**
Identifier for a semantic category.

**Q9. What is instance ID?**
Identifier distinguishing one object instance.

**Q10. What task is SAM commonly used for?**
Promptable object mask generation.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
