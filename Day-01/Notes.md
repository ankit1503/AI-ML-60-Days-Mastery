# Day 01 — What Is AI, Machine Learning, and Deep Learning?

**Level:** Absolute beginner · **Time:** 2–3 hours

## Outcomes
Distinguish AI, ML and DL; explain rule-based programming versus learning; identify data, model, loss and optimization; place the SAM project in the AI stack.

## 1. Start with an image-segmentation example
Imagine selecting the foreground object in a photograph. A rule-based program might mark pixels based on brightness or color thresholds. It can work in controlled conditions but fail when lighting, object shape or background changes.

A machine-learning system learns patterns from examples. We provide images and labels (such as foreground masks), choose a model and objective, and optimize parameters. The trained model predicts a mask for a new image.

The key difference is who supplies the decision logic:
- Rule-based programming: developer writes explicit rules.
- Machine learning: developer designs the learning procedure and objective; data helps determine parameters.
- Deep learning: learned function is represented by a multi-layer neural network.

## 2. AI, ML and DL

    Artificial Intelligence
    ├── Search, planning, logic, expert systems
    └── Machine Learning
        ├── Classical ML: linear models, trees, SVMs
        └── Deep Learning
            ├── CNNs
            ├── RNNs
            └── Transformers / Vision Transformers

AI is the broad field. ML is one approach to AI: learn patterns from data rather than manually encoding every case. DL is a family of ML methods using neural networks with multiple layers.

A chess search engine can be AI without deep learning. Linear regression is ML but not deep learning. A Vision Transformer is deep learning and therefore also ML.

## 3. Four ingredients of a learning system
1. Data: examples the system learns from.
2. Model: a parameterized function mapping inputs to outputs.
3. Loss/objective: numerical measure of prediction error.
4. Optimization: procedure that adjusts parameters to reduce loss.

    Input + label -> Model -> Prediction
                         |         |
                         +-- Loss -+
                              |
                       Optimizer updates
                         model weights

Training updates parameters using examples and gradients. Inference uses trained parameters to predict; ordinary inference does not update model weights.

## 4. Formal view
A model is f_theta(x), where x is input, theta is trainable parameters and f_theta(x) is prediction.

Training searches for parameters that minimize average loss:

    theta* = argmin_theta (1/N) sum_i L(f_theta(x_i), y_i)

Here y_i is the expected answer. Understand the story: predict, measure error, adjust parameters, repeat.

## 5. Where SAM fits
Segment Anything is a deep-learning computer-vision model for promptable image segmentation. A user supplies a point, box or mask prompt. SAM uses an image encoder, prompt encoder and mask decoder to predict candidate masks.

The mobile product is larger than the model:
- Android/Kotlin UI collects image and prompt.
- C++/JNI can bridge app code to native inference.
- A runtime executes the exported model on CPU, GPU or NPU.
- Pre/post-processing converts data to the expected formats.
- UI renders the resulting mask.

A correct model with incorrect preprocessing, tensor layout or coordinate scaling can still produce bad results.

## 6. Data splits
- Training: used to calculate gradients and update parameters.
- Validation: used to compare configurations and tune hyperparameters.
- Test: held back for final, less-biased evaluation.
- Production: real user inputs after deployment.

Repeatedly tuning against the test set leaks test information into development.

## 7. Common misunderstandings
- AI always means neural networks: false.
- A model learns without engineering: false; data, architecture, objective and evaluation are designed.
- High training accuracy guarantees a good app: false; robustness, latency, memory and UX matter.
- Inference means training: false.

## 8. Exercise with answers
Classify: (1) brightness threshold rule, (2) decision tree fitted on labeled data, (3) CNN image classifier, (4) ViT using patch tokens.
**Answers:** rule-based processing; classical ML; deep learning; deep learning.

## 9. Interview questions
**What is AI vs ML vs DL?** AI is the broad field; ML learns from data; DL uses multi-layer neural networks.  
**Can AI exist without ML?** Yes, for example symbolic reasoning or search.  
**What is a model?** A parameterized function mapping inputs to predictions.  
**Training vs inference?** Training updates parameters; inference uses fixed learned parameters.  
**What makes a model production-ready?** Correct preprocessing, compatible runtime, bounded latency/memory, robust behavior and monitoring.

## Revision checklist
Explain a learned parameter in plain language; draw the training loop; explain why SAM is deep learning and why the Android app around it is a larger system.

## Next lesson
Day 02 introduces scalars, vectors, matrices and tensors—the language used to describe images, embeddings and attention.


## 10. Coding from zero: write a tiny rule-based image classifier

Before learning ML, understand what ordinary code does. Imagine a tiny input describing an image's brightness. We will write a rule that labels it bright or dark. This is not a real image model; it is a small example of hand-written logic.

    def classify_brightness(brightness):
        if brightness >= 128:
            return "bright"
        return "dark"

    examples = [20, 90, 128, 200]
    for value in examples:
        result = classify_brightness(value)
        print(value, "->", result)

**Understand every line:** def creates a reusable function. The function receives one input called brightness. if checks a condition. return sends the answer back. The for loop runs the same function for each value.

### Now change it yourself
1. Change the threshold from 128 to 100. Predict which answers change before running it.
2. Add a third output called medium for values from 80 through 150.
3. Test values 0, 80, 150 and 255. What happens at the boundaries?
4. Add a check that rejects values below 0 or above 255.

**Challenge solution:**

    def classify_brightness(brightness):
        if not 0 <= brightness <= 255:
            raise ValueError("brightness must be from 0 to 255")
        if brightness < 80:
            return "dark"
        if brightness <= 150:
            return "medium"
        return "bright"

This example shows the difference between a manually written rule and a learned model. In later lessons, you will write code that learns useful numbers (weights) from examples rather than choosing every threshold yourself.
