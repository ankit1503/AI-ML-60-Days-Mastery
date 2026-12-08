# Day 01 — AI, Machine Learning, and Deep Learning

**Time:** 2–3 hours | **Level:** Beginner

**Outcome:** Explain AI/ML/DL, distinguish rule-based programming from learning, and identify where SAM fits.

## 1. The big picture

**Artificial Intelligence (AI)** is the broad field of building systems that perform tasks associated with intelligent behavior: perception, language understanding, planning, and decision-making.

**Machine Learning (ML)** is a subfield of AI. Instead of writing every decision rule manually, we provide examples and a learning algorithm so a system can infer patterns from data.

**Deep Learning (DL)** is a subfield of ML that uses neural networks with multiple layers to learn useful representations.

```text
Artificial Intelligence (AI)
└── Machine Learning (ML)
    └── Deep Learning (DL)
```

This nesting is conceptual. Not every AI system uses ML, and not every ML system uses deep learning.

## 2. Traditional programming vs ML

Traditional programming:

```text
Input + human-written rules → Output
```

A programmer explicitly defines the logic. For example, a brightness filter can classify a pixel as bright if its value is above a chosen threshold.

Machine learning:

```text
Training examples + learning algorithm → Trained model
New input + trained model → Prediction
```

For example, we provide labeled cat and dog images. A learning algorithm adjusts model parameters so predictions improve on examples the model has not seen.

The model does not learn a human-readable definition of a cat. It adjusts numerical parameters to capture patterns useful for the task.

## 3. Essential vocabulary

- **Data:** Examples used by a system, such as images.
- **Feature:** Measurable input or representation used by a model. Deep learning can learn useful features automatically.
- **Label:** Expected answer for a training example, such as a class or segmentation mask.
- **Model:** A parameterized function mapping inputs to outputs.
- **Parameter:** A learned numerical value inside a model.
- **Training:** Adjusting parameters using data and an objective.
- **Inference:** Using a trained model to produce a prediction for new input.
- **Generalization:** Performing well on data not seen during training.
- **Loss:** A numerical measure of prediction error.
- **Epoch:** One pass through the training dataset.

For segmentation, a sample can contain an RGB photograph as input and a pixel-level mask as its label.

## 4. Where does SAM fit?

Segment Anything Model (SAM) is a deep-learning computer-vision model for promptable image segmentation. Given an image and a prompt (such as a point or box), it predicts one or more masks.

```text
Image ───────────────┐
                     ├─> SAM ─> Predicted segmentation mask
Point / box prompt ──┘
```

High-level architecture:

```text
Image → Image Encoder → Image Embedding ───────────┐
                                                    ├→ Mask Decoder → Mask(s)
Point / Box / Mask Prompt → Prompt Encoder ─────────┘
```

For now, learn each block's purpose. Days 37–41 cover the architecture in detail.

## 5. How does a model learn?

A model has parameters—numbers that influence its output.

1. The model receives an input.
2. It produces a prediction.
3. A loss function compares the prediction with the expected answer.
4. An optimizer adjusts parameters to reduce the loss.
5. The process repeats across many examples.

```text
Input → Model → Prediction
                  │
Expected answer ──┴→ Loss → Parameter update → Repeat
```

Remember: **training adjusts parameters; inference uses learned parameters.**

## 6. Three common learning setups

- **Supervised learning:** Examples include expected labels. Example: images labeled cat or dog.
- **Unsupervised learning:** Data has no explicit target labels; algorithms find structure. Example: grouping customers by behavior.
- **Reinforcement learning:** An agent takes actions and receives rewards or penalties. Example: learning to navigate a simulated environment.

SAM is generally used as a trained model at inference time. Its use is not reinforcement learning merely because a person supplies a prompt.

## 7. Mini practical — rule-based classifier

This is **not ML**; the threshold is explicitly chosen by the programmer.

```python
def classify_brightness(mean_pixel_value):
    if mean_pixel_value > 127:
        return "bright"
    return "dark"

print(classify_brightness(180))  # bright
print(classify_brightness(60))   # dark
```

Try changing the threshold to 100. Test values 80, 100, 120, and 200. Explain why the code does not learn from examples.

## 8. Interview questions and answers

**1. What is AI?**  
The field of building systems that perform tasks associated with intelligent behavior, such as perception, reasoning, language, and decision-making.

**2. What is ML?**  
A subset of AI where systems learn patterns from data to make predictions or decisions.

**3. How is deep learning different from ML?**  
Deep learning is ML based on multi-layer neural networks that learn representations from data.

**4. Is every AI system based on ML?**  
No. Rule-based expert systems and search/planning systems can be AI without ML.

**5. What is a model?**  
A parameterized mathematical function mapping input data to an output.

**6. What is training?**  
Adjusting model parameters using data and an objective such as minimizing loss.

**7. What is inference?**  
Using a trained model to produce predictions for new inputs.

**8. Feature vs label?**  
A feature is input information; a label is the target answer the model learns to predict.

**9. What is generalization?**  
The ability to perform well on data not seen during training.

**10. Is SAM an AI, ML, or DL model?**  
SAM is an AI system built using deep learning, which is a subset of ML.

## 9. Exercises — complete before Day 02

1. Draw the AI → ML → DL relationship and give an example of each.
2. Explain traditional programming versus ML in your own words.
3. Define data, feature, label, model, training, and inference.
4. Describe the input and output of an image-segmentation model.
5. Explain SAM's image encoder, prompt encoder, and mask decoder at a high level.
6. Run and modify the brightness classifier.
7. Write five interview answers without looking at this lesson.

## 10. Self-assessment

Score each item 0 (cannot explain) to 2 (can explain confidently):
- [ ] I can explain AI, ML, and DL.
- [ ] I can compare rule-based programming with ML.
- [ ] I understand data, features, labels, and models.
- [ ] I can distinguish training from inference.
- [ ] I can explain SAM's high-level purpose and inputs/outputs.

**Target:** 8/10 or higher.

## Quick revision
- AI is the broad field; ML is a subset of AI; DL is a subset of ML.
- Traditional programs follow explicit rules; ML models learn patterns from examples.
- Training adjusts parameters; inference uses the trained model.
- SAM is a promptable image-segmentation model.
- SAM's high-level blocks are image encoder, prompt encoder, and mask decoder.

**Next:** Day 02 — Numbers, vectors, matrices, and tensors.
