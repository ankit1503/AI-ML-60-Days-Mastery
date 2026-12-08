# Day 21 — Training Loop, Validation, and Checkpointing

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
A standard training loop iterates batches, runs forward pass, computes loss, clears gradients, backpropagates, and updates parameters. Validation runs without updates. Save model state_dict and enough metadata to reproduce preprocessing and configuration.

## 2. Worked example / key equation
For each batch: optimizer.zero_grad(); logits=model(x); loss=criterion(logits,y); loss.backward(); optimizer.step(). Validation uses model.eval() and torch.no_grad().

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import torch
import torch.nn as nn
model = nn.Linear(1, 1)
opt = torch.optim.SGD(model.parameters(), lr=0.05)
loss_fn = nn.MSELoss()
x = torch.tensor([[1.],[2.],[3.]])
y = 2*x
for epoch in range(100):
    opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()
print(model.weight.item(), model.bias.item())
torch.save(model.state_dict(), 'model.pt')
```

## 4. Practical exercises
1. Write a full train/validation loop
2. record losses
3. save and reload state_dict
4. verify predictions match after reload.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What are the steps in a training iteration?**
Forward, loss, zero gradients, backward, optimizer update.

**Q2. Why shuffle training data?**
Reduce order effects and improve batch mixing.

**Q3. Why not update during validation?**
Validation estimates performance without fitting to it.

**Q4. What is model.train()?**
Enables training behavior for modules like dropout and batch norm.

**Q5. What is model.eval()?**
Enables evaluation behavior.

**Q6. What is a checkpoint?**
Saved model state and often optimizer/configuration metadata.

**Q7. Why save state_dict?**
It stores learnable parameters and buffers in a portable way.

**Q8. What is reproducibility?**
Ability to repeat an experiment under controlled conditions.

**Q9. What is a learning curve?**
Plot of training/validation metrics over epochs.

**Q10. What is early stopping?**
Stop training when validation performance ceases to improve.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 22 in the roadmap.
