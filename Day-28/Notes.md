# Day 28 — RNN and LSTM Intuition

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
Explain the core concepts, work through the equation, run the example, and connect the topic to image segmentation.

## 1. Core concepts
RNNs process sequences while carrying hidden state. Long-range learning is difficult due to vanishing/exploding gradients. LSTMs use gates and a cell state to regulate information flow. Transformers replace recurrence with attention-based token interaction.

## 2. Equation / worked example
RNN: h_t=φ(Wx x_t+Wh h_(t−1)+b). LSTM gates control forgetting, writing, and exposing cell information.

## 3. Hands-on implementation
```python
import numpy as np
def step(x,h,wx,wh,b): return np.tanh(wx@x+wh@h+b)
print(step(np.array([1.]),np.array([0.]),np.array([[.5]]),np.array([[.2]]),np.array([0.])))
```

## 4. Practical exercises
1. Trace three scalar sequence steps
2. explain why order matters
3. compare recurrent and parallel attention processing.

## 5. SAM / mobile engineering connection
Keep image preprocessing, coordinate transforms, tensor layout, dtype, and output postprocessing explicit. Validate against a trusted reference implementation. For mobile, measure encoder/decoder latency, memory, and end-to-end response on the actual device.

## 6. Interview questions and answers
**Q1. What is an RNN?**
Network carrying hidden state across sequence steps.

**Q2. What is hidden state?**
Representation summarizing prior context.

**Q3. Why RNNs struggle with long sequences?**
Gradients can vanish or explode.

**Q4. What is an LSTM?**
Gated recurrent network with a cell state.

**Q5. What does forget gate do?**
Controls information removed from cell state.

**Q6. What does input gate do?**
Controls information written to cell state.

**Q7. What does output gate do?**
Controls information exposed as hidden state.

**Q8. Why Transformers?**
Direct token interactions and parallelizable training.

**Q9. Are RNNs obsolete?**
No; they can suit streaming or constrained tasks.

**Q10. What is a sequence model?**
Model that processes ordered data.

## 7. Self-check
- [ ] I can explain the topic without reading.
- [ ] I can derive or interpret the equation and shapes.
- [ ] I ran or adapted the code.
- [ ] I completed the exercises.
- [ ] I can connect the topic to a segmentation pipeline.

**Completion target:** 8/10 confidence. Repeat the lesson if needed.
