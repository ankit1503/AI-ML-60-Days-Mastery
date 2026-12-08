# Day 45 — Fine-Tuning and LoRA

**Study time:** 2–3 hours · **Level:** Beginner to interview-ready

## Learning outcomes
Understand the concepts, work through the equation, run the example, and explain the engineering trade-offs.

## 1. Core concepts
Fine-tuning adapts pretrained weights to a target dataset. Full fine-tuning updates many parameters; parameter-efficient tuning updates a small subset. LoRA adds low-rank trainable matrices to selected weight projections while freezing base weights. Validate with held-out data and watch for overfitting/catastrophic forgetting.

## 2. Equation / worked example
W'=W+BA; B∈R^(dout×r), A∈R^(r×din). LoRA parameters=r(din+dout), often far fewer than din×dout.

## 3. Hands-on implementation
```python
import torch
import torch.nn as nn
class LoRALinear(nn.Module):
 def __init__(self,base,r=4):
  super().__init__(); self.base=base
  for p in base.parameters(): p.requires_grad=False
  self.A=nn.Parameter(torch.randn(r,base.in_features)*.01)
  self.B=nn.Parameter(torch.zeros(base.out_features,r))
 def forward(self,x): return self.base(x)+x@self.A.T@self.B.T
m=LoRALinear(nn.Linear(16,8),2)
print(sum(p.numel() for p in m.parameters() if p.requires_grad))
```

## 4. Practical exercises
1. Compare LoRA and full parameter counts
2. freeze a backbone
3. design a train/validation split
4. plan adapter merge and export validation.

## 5. SAM / mobile engineering connection
For segmentation, keep preprocessing, coordinates, tensor layout, dtype, and postprocessing explicit. Validate against a trusted reference. For mobile, measure encoder/decoder latency, memory, and end-to-end response on target hardware. Record exact model, SDK, runtime, and device versions.

## 6. Interview questions and answers
**Q1. What is fine-tuning?**
Adapting pretrained parameters with task data.

**Q2. What is transfer learning?**
Reusing pretrained knowledge for a new task.

**Q3. What is LoRA?**
Low-rank trainable update added to frozen weights.

**Q4. What is rank r?**
Inner dimension controlling adapter capacity.

**Q5. Why freeze base weights?**
Reduce trainable parameters and optimizer memory.

**Q6. Where can LoRA be applied?**
Selected linear projections or supported modules.

**Q7. What is catastrophic forgetting?**
Loss of previously learned capabilities.

**Q8. Why validation data?**
Detect overfit and choose settings.

**Q9. What is adapter merging?**
Folding learned update into base weights.

**Q10. What check before deployment?**
Base compatibility, merged behavior, precision, and runtime support.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can interpret the equation and tensor shapes.
- [ ] I ran or adapted the example.
- [ ] I completed the exercises.
- [ ] I can connect this topic to a segmentation/mobile pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
