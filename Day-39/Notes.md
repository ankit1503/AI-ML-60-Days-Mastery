# Day 39 — SAM Prompt Encoder

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
Prompt encoder maps user guidance to embeddings. Sparse prompts include point coordinates with labels and boxes; dense prompts can include masks. Coordinates must be transformed consistently with image resize/padding. Positive/foreground and negative/background points have different labels.

## 2. Equation / worked example
Point=(x,y,label). Box commonly uses two corners. If image is resized by scale s and padded by (px,py), transformed coordinate=(s*x+px,s*y+py).

## 3. Hands-on implementation
```python
points=[(120,80),(160,90)]; labels=[1,0]
box=(40,30,220,180)
print(points,labels,box)
```

## 4. Practical exercises
1. Create positive/negative points
2. map original coordinates to resized/padded coordinates
3. test boundary clicks.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What is sparse prompt?**
Small set of points or boxes.

**Q2. What is dense prompt?**
Spatial input such as a mask.

**Q3. Why point labels?**
Distinguish foreground and background guidance.

**Q4. How represent box?**
Two corners or equivalent coordinates.

**Q5. Why coordinate transforms?**
Prompts must align with transformed image.

**Q6. What is foreground point?**
Point indicating desired object.

**Q7. What is background point?**
Point indicating region to exclude.

**Q8. Can prompts be combined?**
Yes.

**Q9. What is prompt embedding?**
Learned representation of guidance.

**Q10. What if coordinate scale is wrong?**
Prompt refers to incorrect image locations.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
