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



---

# Day 1 — Classroom lesson: AI, ML, Deep Learning and your first Python program

## Learning outcomes

By the end of this lesson, you should be able to:
- explain AI, ML and Deep Learning in simple language;
- distinguish ordinary rule-based programming from learning from examples;
- explain dataset, feature and label;
- identify Python integers, floats, strings and booleans;
- write variables, conditions, loops and functions;
- build and test a tiny rule-based image-brightness classifier;
- explain why that classifier is not yet machine learning.

## 1. What is Artificial Intelligence?

Imagine you have 10,000 photographs in your phone and search for “dog”. The Gallery app returns photographs that contain dogs. It does not have a person checking every photograph. Software analyzes the images and predicts which ones contain a dog.

Artificial Intelligence (AI) is the broad field of making computers perform tasks that normally require human-like abilities, such as recognizing images, understanding speech, planning or making decisions.

Examples include face recognition, speech recognition, driver-assistance systems, image segmentation and chatbots.

## 2. Traditional programming versus Machine Learning

Suppose you want to decide whether a pixel is bright or dark.

In traditional programming, you write the rule yourself:

    if pixel_value >= 128:
        label = "bright"
    else:
        label = "dark"

The computer follows your rule. It has not learned the threshold; you selected 128.

In Machine Learning, you provide examples and their correct answers. The learning algorithm finds patterns or parameters that help it predict answers for new examples.

For a house-price model, inputs might be house size and bedroom count. The label is the actual sale price. In image classification, the input is an image and the label might be “cat”. In segmentation, the target label is a pixel mask.

## 3. AI, ML and Deep Learning

- AI is the broad field.
- ML is a part of AI where systems learn patterns from data.
- Deep Learning is a part of ML that uses neural networks with multiple layers.

Computer Vision is the field concerned with understanding images and videos. Deep Learning is one of the major techniques used in modern computer vision.

## 4. Three words you must know

**Dataset:** a collection of examples used to train, validate or test a model.

**Feature:** information supplied to a model as input. For house prices, size and bedroom count are features.

**Label:** the correct answer associated with an example. For house prices, it is the actual price. For a segmentation image, it is the ground-truth mask.

A model learns from training examples. Validation data helps us make development decisions. Test data is held back for a final, less biased evaluation. We will study data splits properly on Day 7.

## 5. Python: your first programming language for this course

Python is widely used in AI/ML because its ecosystem includes NumPy, pandas, Matplotlib and PyTorch.

Run this:

    print(10 + 20)

Expected output:

    30

print displays a value. The expression 10 + 20 is calculated before it is printed.

### 5.1 Variables

    age = 31
    name = "Ankit"
    height = 5.9
    is_learning_ai = True

A variable is a name that refers to a stored value. The equals sign assigns a value to the variable.

### 5.2 Data types

| Type | Meaning | Example |
|---|---|---|
| int | Whole number | 31 |
| float | Decimal number | 5.9 |
| str | Text | "Ankit" |
| bool | True or False | True |

Inspect types:

    age = 31
    name = "Ankit"
    height = 5.9

    print(type(age))
    print(type(name))
    print(type(height))

Expected types are int, str and float.

Why types matter in ML: image pixels may initially be uint8 values from 0 to 255. Neural-network inputs are commonly converted to float32. A tensor with the wrong dtype can cause errors or unintended calculations.

### 5.3 Arithmetic operators

    a = 10
    b = 3

    print(a + b)   # 13
    print(a - b)   # 7
    print(a * b)   # 30
    print(a / b)   # 3.333...
    print(a ** b)  # 1000
    print(a % b)   # 1

** means power. % means remainder.

### 5.4 Conditions

    pixel_value = 200

    if pixel_value >= 128:
        print("Bright pixel")
    else:
        print("Dark pixel")

The if statement checks a condition. If it is true, the indented block runs. Otherwise the else block runs.

Try changing pixel_value to 50. Predict the output before running the program.

### 5.5 Loops

    pixels = [10, 50, 100, 180, 240]

    for pixel in pixels:
        if pixel >= 128:
            print("Bright")
        else:
            print("Dark")

A for loop takes each item from the list, one by one. The variable pixel refers to the current item.

### 5.6 Functions

    def classify_pixel(pixel_value):
        if pixel_value >= 128:
            return "Bright"
        return "Dark"

    result = classify_pixel(200)
    print(result)

- def starts a function definition.
- classify_pixel is the function name.
- pixel_value is an input parameter.
- return sends the answer back to the caller.
- result stores the returned answer.

A function is a reusable piece of code. Later, you will write functions for image preprocessing, model inference, loss calculation and post-processing.

## 6. Mini-project: simple image-brightness classifier

We will represent a tiny grayscale image as a list of nine pixel values. This is a simplified representation to learn Python; it is not yet a real image-processing model.

    image_pixels = [
        20, 40, 60,
        180, 200, 220,
        100, 120, 140
    ]

Calculate the average:

    total = sum(image_pixels)
    count = len(image_pixels)
    average = total / count
    print(average)

Expected average:

    120.0

Classify it:

    if average >= 128:
        print("Bright Image")
    else:
        print("Dark Image")

Expected output:

    Dark Image

Now make it reusable:

    def classify_image(image_pixels):
        if len(image_pixels) == 0:
            raise ValueError("image_pixels cannot be empty")

        average = sum(image_pixels) / len(image_pixels)

        if average >= 128:
            return "Bright Image"

        return "Dark Image"


    image1 = [20, 40, 60]
    image2 = [180, 200, 220]

    print(classify_image(image1))
    print(classify_image(image2))

Expected output:

    Dark Image
    Bright Image

This is rule-based programming, not ML. We chose the threshold ourselves. In a later lesson, you will learn how a model can learn parameters from labelled examples.

## 7. Make the code safer

A good programmer considers invalid input. What if the list is empty? Without checking, division by zero occurs.

The function above raises a ValueError for an empty list. This is called input validation: checking that a function has received acceptable input before doing its work.

Try these inputs:
- [0, 0, 0]
- [255, 255, 255]
- [127, 128]
- []

Predict each output before running it.

## 8. Your coding practice — do not just copy

Complete these in order:

1. Write a program that stores two numbers and prints their sum.
2. Store a pixel value and print whether it is bright or dark.
3. Create a list of ten pixel values and use a loop to classify each one.
4. Write calculate_average(values) as a function.
5. Write classify_image(values, threshold) so the threshold is passed as an argument rather than hardcoded.
6. Add an empty-list check.
7. Add a third label: “medium” for average values from 80 through 150. Define the boundary behavior carefully.
8. Rebuild the final program without looking at the notes.

### Worked challenge solution

    def classify_image(values, threshold=128):
        if len(values) == 0:
            raise ValueError("values cannot be empty")

        average = sum(values) / len(values)

        if average < 80:
            return "Dark"
        elif average <= 150:
            return "Medium"
        else:
            return "Bright"


    print(classify_image([10, 20, 30]))
    print(classify_image([100, 120, 140]))
    print(classify_image([180, 200, 220]))

Expected output:

    Dark
    Medium
    Bright

## 9. Common beginner mistakes

- Using = when you meant ==. One assigns a value; the other compares values.
- Forgetting indentation after if, else, for or def.
- Forgetting that Python lists start at index 0.
- Printing a function's result instead of returning it, then wondering why another function cannot use it.
- Dividing by the length of an empty list.
- Copying code without predicting what it does.

When an error occurs, read the final line of the traceback first. It usually gives the error type and message. Then inspect the line in your own code that caused it.

## 10. Day 1 interview questions

**Q1. What is Artificial Intelligence?**  
AI is the broad field of building systems that perform tasks associated with human-like intelligence, such as perception, language understanding or decision-making.

**Q2. What is Machine Learning?**  
ML is a part of AI in which algorithms learn patterns from examples/data to make predictions or decisions.

**Q3. What is Deep Learning?**  
Deep Learning is a part of ML that uses neural networks with multiple layers to learn representations from data.

**Q4. What is the difference between AI and ML?**  
AI is the broader goal/field. ML is one approach used to build AI systems.

**Q5. What is a dataset?**  
A collection of examples used for training, validation or testing.

**Q6. What is a feature?**  
An input property used by a model to make a prediction.

**Q7. What is a label?**  
The correct target associated with an example.

**Q8. Is the brightness program Machine Learning?**  
No. It uses a manually selected threshold. It is traditional rule-based programming.

**Q9. Why do we use functions?**  
Functions package logic into reusable units with inputs and outputs.

**Q10. Why are data types important in AI?**  
Numerical libraries and model operations expect particular types. For example, image data is often converted to float32 before neural-network inference.

## 11. Day 1 self-test

Try answering without scrolling up:

1. Explain AI, ML and Deep Learning in your own words.
2. Give one example of traditional programming and one of ML.
3. In an image segmentation dataset, what is the input and what is the label?
4. What does return do?
5. What is the difference between = and ==?
6. Why does an empty list break the average calculation?
7. Why is our brightness classifier not an ML model?

**Completion criterion:** You can explain the concepts simply and write the final classify_image function from memory, including empty-input handling and your own test cases.

## 12. How Day 1 connects to Day 2

Today, you represented image pixels using a normal Python list. Real images contain thousands or millions of pixel values. Python lists are not the most efficient way to perform large mathematical operations on these values.

Tomorrow we will learn:
- how an image is represented as a grid of numbers;
- rows, columns, channels, height and width;
- Python lists versus NumPy arrays;
- how to inspect an image's shape and data type;
- how to create a small image-like array and manipulate its pixels.

This leads directly to tensors, which are the data structures used throughout PyTorch, CNNs, Transformers and SAM.


---

# Day 1 visual guide — learn the ideas with diagrams

These diagrams are part of the lesson. Study each one, then explain it aloud without reading the caption.

## Visual 1: AI, ML and Deep Learning

![AI contains ML, and ML contains Deep Learning](images/ai-ml-dl-map.svg)

Read from the outside inward:
- AI is the largest field.
- ML is one approach inside AI.
- Deep Learning is one family of ML methods.
- A rule-based chess/search system can be AI without being ML. A neural-network model is DL, ML and AI.

## Visual 2: Traditional programming versus Machine Learning

![Comparison of rule-based programming and machine learning](images/rule-based-vs-ml.svg)

On the left, a developer chooses the threshold and the computer follows it. On the right, the developer supplies examples and a learning algorithm fits model parameters. ML still requires engineering decisions; it does not magically discover the task by itself.

**Check yourself:** In our brightness function, who chose the number 128? If your answer is “the programmer”, you understand why it is rule-based.

## Visual 3: The training loop

![Training loop from examples to loss and optimizer](images/ml-training-loop.svg)

Follow the arrows:
1. Training data contains inputs and expected answers.
2. The model produces predictions using its current weights.
3. The loss function compares predictions with expected answers.
4. The optimizer uses the error signal to update weights.
5. The process repeats.

During inference, the trained model receives a new input and predicts using fixed weights. It normally does not run the optimizer.

## Visual 4: SAM inside a mobile application

![Mobile image segmentation pipeline](images/sam-mobile-pipeline.svg)

A user selects an image and gives a prompt. The app prepares tensors, the model runs, the output mask is converted back to image coordinates, and the UI draws the overlay. The app and model must agree on image size, channel order, normalization, tensor layout and coordinate conventions.

This is a conceptual pipeline. Exact components and runtime placement depend on the phone, exported model and implementation.

## Diagram-based revision exercise

Without looking at the diagrams, draw four boxes for the AI/ML/DL hierarchy, the training loop and the mobile segmentation pipeline. For the rule-based comparison, write one sentence explaining who chooses the threshold. Then compare your drawing with these visuals and correct anything missing.
