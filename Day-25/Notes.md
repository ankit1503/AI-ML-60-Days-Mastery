# Day 25 — Classification and Object Detection

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
Classification assigns a label to an image/crop. Detection predicts classes and boxes for multiple objects. Detectors often contain backbone, feature neck, and prediction head. Non-maximum suppression removes redundant overlapping boxes.

## 2. Equation / worked example
Box=(xmin,ymin,xmax,ymax); area=max(0,xmax−xmin)×max(0,ymax−ymin). Box IoU=intersection/union.

## 3. Hands-on implementation
```python
def area(b): return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def iou(a,b):
 x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
 inter=max(0,x2-x1)*max(0,y2-y1)
 return inter/(area(a)+area(b)-inter)
print(iou((0,0,10,10),(5,5,15,15)))
```

## 4. Practical exercises
1. Draw classification vs detection outputs
2. calculate box IoU
3. explain NMS
4. compare one-stage and two-stage detectors.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What is classification?**
Assigning one or more labels to an image.

**Q2. What is object detection?**
Predicting object classes and bounding boxes.

**Q3. What is a bounding box?**
Rectangle localizing an object.

**Q4. What is a backbone?**
Feature extractor.

**Q5. What is a detection head?**
Predicts classes and box coordinates.

**Q6. What is NMS?**
Suppresses redundant overlapping detections.

**Q7. What is IoU?**
Intersection-over-union overlap measure.

**Q8. What is mAP?**
Mean average precision across classes and IoU thresholds.

**Q9. One-stage vs two-stage?**
Direct dense prediction versus proposal-then-refine.

**Q10. How does segmentation differ?**
It predicts pixel-level regions rather than only boxes.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
