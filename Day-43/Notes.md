# Day 43 — Segmentation Losses: BCE, Dice, and Focal

**Study time:** 2–3 hours · **Level:** Beginner to interview-ready

## Learning outcomes
Understand the concepts, work through the equation, run the example, and explain the engineering trade-offs.

## 1. Core concepts
Binary cross-entropy measures pixel-wise probability error. Dice loss optimizes overlap and helps with foreground imbalance. Focal loss downweights easy examples. Combined losses are common. Use logits-based stable loss functions where possible.

## 2. Equation / worked example
BCE=−[y log p+(1−y)log(1−p)]. Dice=1−(2Σpy+ε)/(Σp+Σy+ε). Focal=−α(1−p_t)^γ log(p_t).

## 3. Hands-on implementation
```python
import torch
import torch.nn as nn
logits=torch.tensor([[[[1.2,-.7],[.3,2.0]]]])
target=torch.tensor([[[[1.,0.],[0.,1.]]]])
print(nn.BCEWithLogitsLoss()(logits,target).item())
```

## 4. Practical exercises
1. Compute one-pixel BCE
2. implement soft Dice
3. vary focal gamma
4. explain class imbalance effects.

## 5. SAM / mobile engineering connection
For segmentation, keep preprocessing, coordinates, tensor layout, dtype, and postprocessing explicit. Validate against a trusted reference. For mobile, measure encoder/decoder latency, memory, and end-to-end response on target hardware. Record exact model, SDK, runtime, and device versions.

## 6. Interview questions and answers
**Q1. What does BCE measure?**
Pixel-wise binary probability mismatch.

**Q2. Why BCEWithLogitsLoss?**
Combines sigmoid and BCE stably.

**Q3. What is Dice loss?**
One minus soft overlap coefficient.

**Q4. Why use Dice?**
Directly rewards region overlap.

**Q5. What is focal loss?**
Emphasizes hard examples.

**Q6. What does gamma control?**
Down-weighting of easy examples.

**Q7. What is alpha?**
Class-balancing factor.

**Q8. Can losses be combined?**
Yes, e.g. BCE plus Dice.

**Q9. What is class imbalance?**
Unequal pixel counts across classes.

**Q10. Why soft Dice?**
Differentiable before hard thresholding.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can interpret the equation and tensor shapes.
- [ ] I ran or adapted the example.
- [ ] I completed the exercises.
- [ ] I can connect this topic to a segmentation/mobile pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
