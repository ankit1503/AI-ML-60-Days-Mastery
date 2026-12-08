# Day 46 — PyTorch Checkpoints and state_dict

**Study time:** 2–3 hours · **Level:** Beginner to interview-ready

## Learning outcomes
Understand the concepts, work through the equation, run the example, and explain the engineering trade-offs.

## 1. Core concepts
state_dict maps parameter/buffer names to tensors. Save model weights separately from model code/config. Training checkpoints may include optimizer, scheduler, epoch, and RNG state. Architecture must match keys/shapes. Load only trusted checkpoints and map tensors to the intended device.

## 2. Equation / worked example
torch.save(model.state_dict(),path); model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)). A checkpoint is not automatically a deployment graph.

## 3. Hands-on implementation
```python
import torch
import torch.nn as nn
m=nn.Linear(4,2); torch.save(m.state_dict(),'weights.pt')
n=nn.Linear(4,2); n.load_state_dict(torch.load('weights.pt',map_location='cpu',weights_only=True))
print(torch.equal(m.weight,n.weight))
```

## 4. Practical exercises
1. Save/reload model
2. intentionally change layer size and inspect mismatch
3. save optimizer state for resume.

## 5. SAM / mobile engineering connection
For segmentation, keep preprocessing, coordinates, tensor layout, dtype, and postprocessing explicit. Validate against a trusted reference. For mobile, measure encoder/decoder latency, memory, and end-to-end response on target hardware. Record exact model, SDK, runtime, and device versions.

## 6. Interview questions and answers
**Q1. What is state_dict?**
Mapping of parameter and buffer names to tensors.

**Q2. Does it contain model code?**
No, architecture must be defined separately.

**Q3. What is training checkpoint?**
State for resuming training, often optimizer and epoch too.

**Q4. Why map_location?**
Load tensors on chosen device.

**Q5. What is strict loading?**
Require matching parameter keys.

**Q6. What causes size mismatch?**
Architecture dimensions differ.

**Q7. Why use weights_only?**
Safer restricted loading for weights where supported.

**Q8. What should accompany weights?**
Config, preprocessing, label map, and version details.

**Q9. Can .pt run directly on phone?**
Not necessarily; export/conversion may be required.

**Q10. What is reproducible inference?**
Same model and preprocessing produce consistent outputs.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can interpret the equation and tensor shapes.
- [ ] I ran or adapted the example.
- [ ] I completed the exercises.
- [ ] I can connect this topic to a segmentation/mobile pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
