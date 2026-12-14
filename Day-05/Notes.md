# Day 05 — Derivatives and Gradients

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
A derivative measures how a scalar function changes as its input changes. A partial derivative varies one input while holding others fixed. A gradient collects partial derivatives. Gradient descent moves parameters opposite the gradient to reduce a differentiable loss.

## 2. Worked example / key equation
For f(w)=w², df/dw=2w. At w=3, gradient=6. With learning rate 0.1, one gradient-descent step gives w'=3−0.1×6=2.4.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
def f(w): return w*w
def grad(w): return 2*w
w, lr = 3.0, 0.1
w = w - lr * grad(w)
print(w)  # 2.4
```

## 4. Practical exercises
1. Differentiate x², 3x+2, and x³ by hand
2. perform three gradient steps for f(w)=(w−4)²
3. explain the effect of learning rate.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is a derivative?**
Instantaneous rate of change of a function.

**Q2. What is a partial derivative?**
Derivative with respect to one variable.

**Q3. What is a gradient?**
Vector of partial derivatives.

**Q4. What is gradient descent?**
Iterative parameter optimization opposite the gradient.

**Q5. What is learning rate?**
Step-size multiplier in an optimizer.

**Q6. What happens if learning rate is too high?**
Updates may overshoot or diverge.

**Q7. What is a local minimum?**
A point no nearby point has lower function value.

**Q8. What is a loss landscape?**
Loss as a function of model parameters.

**Q9. Why do neural networks need gradients?**
To determine how parameters affect loss.

**Q10. What is the chain rule?**
Rule for differentiating composed functions.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 06 in the roadmap.


## Coding ladder: implement gradient descent yourself

The simplest useful example is a function whose minimum is easy to know. Let loss(w) = (w-3)^2. The best value is w=3 because the loss becomes zero there.

### Step A — Write the loss function

    def loss(w):
        return (w - 3) ** 2

### Step B — Write its derivative

    def gradient(w):
        return 2 * (w - 3)

### Step C — Update one parameter

    w = 0.0
    learning_rate = 0.1
    grad = gradient(w)
    w = w - learning_rate * grad
    print(w)  # 0.6

### Step D — Repeat the process

    w = 0.0
    for step in range(20):
        grad = gradient(w)
        w = w - 0.1 * grad
        print(step, w, loss(w))

Notice that w moves toward 3 and the loss becomes smaller. Try learning rates 0.001, 0.1 and 1.1. Compare how quickly the value moves and whether it behaves sensibly.

### Step E — Check the derivative numerically

    def numerical_gradient(function, x, epsilon=1e-5):
        return (function(x + epsilon) - function(x - epsilon)) / (2 * epsilon)

    print(numerical_gradient(loss, 2.0))
    print(gradient(2.0))

The two answers should be close. This finite-difference check is a useful debugging technique when you later implement custom operations.

**Independent task:** Change the loss to (w+2)^2. Predict the minimum, run gradient descent and verify that w moves toward -2.


---

# Day 5 — Full guided explanation: Derivatives, Gradients and Gradient Descent

> **Formula readability note:** Equations in this section are deliberately written in plain text and code blocks as well as explained in words. They remain readable on GitHub even in Markdown viewers that do not render mathematical notation.

## 8. Why a model needs derivatives

Imagine a model predicts whether an image contains a dog. Its prediction is wrong. A neural network contains adjustable numbers called **weights** and **biases**. Training means finding better values for those parameters.

The training loop is:

1. Give an input to the model.
2. Calculate the prediction.
3. Compare prediction with the correct answer using a loss function.
4. Calculate gradients to understand how each parameter affects the loss.
5. Change parameters to reduce the loss.
6. Repeat over many examples.

A derivative tells us how a function changes when its input changes. A gradient extends this idea to a function with many inputs.

## 9. What is a function?

A function is a rule that accepts an input and produces an output.

Example:

    f(x) = x * x

This means multiply x by itself.

| Input x | Calculation | Output f(x) |
|---:|---:|---:|
| 1 | 1 × 1 | 1 |
| 2 | 2 × 2 | 4 |
| 3 | 3 × 3 | 9 |
| 4 | 4 × 4 | 16 |

~~~python
def f(x):
    return x * x

print(f(2))
print(f(3))
print(f(4))
~~~

Output:

~~~text
4
9
16
~~~

In a neural network:

    prediction = model(image, weights)
    loss = loss_function(prediction, target)

Training tries to find weights that make the loss small.

## 10. What is a derivative?

A derivative measures the **instantaneous rate of change** of a function.

In simple language:

> If I change the input a tiny bit, how much does the output change?

Consider:

    f(x) = x * x

Its derivative is:

    f'(x) = 2 * x

At x = 3:

    f'(3) = 2 * 3 = 6

The derivative at x = 3 is 6. It is the slope of the function at that point.

### Understand slope first

Slope tells us how steep a line is.

    slope = change in y / change in x

If y increases by 10 when x increases by 2:

    slope = 10 / 2 = 5

For a curved function, the slope changes from point to point. The derivative gives the slope at one particular point.

![Derivative and tangent-line diagram](images/derivative-slope.svg)

### Positive, negative and zero derivatives

- Positive derivative: the function is increasing as x increases.
- Negative derivative: the function is decreasing as x increases.
- Zero derivative: the tangent is horizontal at that point. It may be a minimum, maximum or flat point.

Do not assume every zero derivative is a minimum.

## 11. Derivatives using small changes

We can estimate a derivative by changing x by a very small amount.

The mathematical definition, written in readable text:

    derivative at x
      = limit as h approaches 0 of
        [f(x + h) - f(x)] / h

The expression inside the limit is called a difference quotient.

Let's use f(x) = x * x at x = 3. Choose h = 0.001.

    f(3)       = 9
    f(3 + h)   = f(3.001) = 9.006001

    approximate derivative
      = (9.006001 - 9) / 0.001
      = 6.001

The exact derivative is:

    f'(x) = 2 * x
    f'(3) = 6

The approximation 6.001 is very close to 6. Making h smaller generally improves the approximation until floating-point rounding errors become significant.

~~~python
def f(x):
    return x * x

x = 3.0
h = 0.001

approx_derivative = (f(x + h) - f(x)) / h
print(approx_derivative)
print("Exact:", 2 * x)
~~~

Output is approximately:

~~~text
6.001
Exact: 6.0
~~~

## 12. Basic derivative rules

Start with these common patterns.

### Rule 1 — derivative of a constant

    f(x) = 7
    f'(x) = 0

The output is always 7, regardless of x. It does not change.

### Rule 2 — derivative of x

    f(x) = x
    f'(x) = 1

Whenever x increases by 1, the output also increases by 1.

### Rule 3 — power rule

    If f(x) = x^n,
    then f'(x) = n * x^(n - 1)

Examples:

    f(x) = x^2       => f'(x) = 2*x
    f(x) = x^3       => f'(x) = 3*x^2
    f(x) = x^4       => f'(x) = 4*x^3

### Rule 4 — constant multiplied by a function

    f(x) = 5 * x^2
    f'(x) = 5 * 2 * x
    f'(x) = 10 * x

### Rule 5 — sum rule

Differentiate each term separately.

    f(x) = x^2 + 3*x + 2
    f'(x) = 2*x + 3 + 0
    f'(x) = 2*x + 3

### Worked practice

Differentiate:

    f(x) = 3*x^2 + 4*x + 7

Step by step:

    derivative of 3*x^2 = 6*x
    derivative of 4*x   = 4
    derivative of 7     = 0

Therefore:

    f'(x) = 6*x + 4

At x = 2:

    f'(2) = 6*2 + 4 = 16

## 13. What is a partial derivative?

So far, our functions had one input variable. A neural network may have thousands or millions of parameters.

Consider:

    f(x, y) = x*x + 3*y

There are two inputs: x and y.

A **partial derivative** measures the change with respect to one variable while keeping the other variable fixed.

### Partial derivative with respect to x

Treat y as a constant.

    f(x, y) = x*x + 3*y
    df/dx = 2*x

The term 3*y becomes zero because y is held fixed.

### Partial derivative with respect to y

Treat x as a constant.

    f(x, y) = x*x + 3*y
    df/dy = 3

### Numerical example

Let x = 2 and y = 4.

    df/dx = 2*x = 2*2 = 4
    df/dy = 3

Interpretation:
- At this point, a small increase in x changes the function at a rate of approximately 4 per unit of x.
- A small increase in y changes the function at a rate of 3 per unit of y.

The phrase “holding the other variable fixed” is essential.

## 14. What is a gradient?

A gradient collects all partial derivatives of a function into one vector.

For:

    f(x, y) = x*x + 3*y

We calculated:

    df/dx = 2*x
    df/dy = 3

So:

    gradient(f) = [2*x, 3]

At x = 2 and y = 4:

    gradient(f) = [4, 3]

For a function with parameters w1, w2 and w3:

    loss = L(w1, w2, w3)

The gradient is:

    gradient(L) = [
        dL/dw1,
        dL/dw2,
        dL/dw3
    ]

Each entry tells us how changing one weight affects the loss, while the other weights are held fixed for that partial derivative.

**Important:** A gradient is a vector, not a single number, when there are multiple input parameters.

## 15. What is a loss function?

A loss function measures how wrong a model's prediction is compared with the target.

A simple example is squared error:

    loss = (prediction - actual)^2

Suppose:

    actual = 10
    prediction = 7

Then:

    loss = (7 - 10)^2
         = (-3)^2
         = 9

If the model predicts 9:

    loss = (9 - 10)^2
         = 1

The second prediction has a smaller loss.

A training algorithm tries to adjust model parameters to reduce the loss.

Different tasks use different loss functions:
- Regression: mean squared error is common.
- Classification: cross-entropy is common.
- Segmentation: combinations such as cross-entropy and Dice loss are common.

## 16. What is gradient descent?

Gradient descent is an optimization algorithm. It updates parameters in the direction that locally reduces the loss.

The update rule for one parameter is:

    new_weight = old_weight - learning_rate * gradient

Read it carefully:

- old_weight: current parameter value.
- gradient: derivative of loss with respect to that parameter.
- learning_rate: controls the step size.
- new_weight: updated parameter.

Why subtract the gradient?

The gradient points in the direction of the steepest local increase. To reduce the function, we move in the opposite direction.

![Gradient descent diagram](images/gradient-descent.svg)

### Complete numerical example

Suppose:

    loss(w) = w * w
    gradient(w) = 2 * w

Start with:

    w = 3
    learning_rate = 0.1

Calculate gradient:

    gradient = 2 * 3 = 6

Update:

    new_w = 3 - (0.1 * 6)
          = 3 - 0.6
          = 2.4

Check the loss:

    old_loss = 3 * 3 = 9
    new_loss = 2.4 * 2.4 = 5.76

The loss decreased from 9 to 5.76. That is a successful update.

### Perform another step

Now w = 2.4.

    gradient = 2 * 2.4 = 4.8

    new_w = 2.4 - (0.1 * 4.8)
          = 2.4 - 0.48
          = 1.92

New loss:

    1.92 * 1.92 = 3.6864

The loss has decreased again.

## 17. Learning rate — why step size matters

The learning rate controls how large each update is.

Consider:

    loss(w) = w * w
    gradient(w) = 2 * w
    starting w = 3

### Small learning rate: 0.01

    new_w = 3 - (0.01 * 6)
          = 2.94

The update is small. Learning may be slow.

### Moderate learning rate: 0.1

    new_w = 3 - (0.1 * 6)
          = 2.4

A larger step moves more quickly toward the minimum in this example.

### Large learning rate: 1.1

    new_w = 3 - (1.1 * 6)
          = -3.6

The update jumps past the minimum at zero. For this particular quadratic, repeated updates with this rate diverge rather than converge.

| Learning rate | Possible behaviour |
|---|---|
| Too small | Very slow learning |
| Suitable | Stable progress |
| Too large | Overshooting, oscillation or divergence |

The suitable learning rate depends on the loss landscape and optimizer. It is not one fixed value for every model.

## 18. Implement gradient descent in Python

We will minimize:

    loss(w) = (w - 3)^2

The minimum is at:

    w = 3

Why? A square cannot be negative, and the loss becomes zero when w equals 3.

Derivative:

    gradient(w) = 2 * (w - 3)

Code:

~~~python
def loss(w):
    return (w - 3) ** 2

def gradient(w):
    return 2 * (w - 3)

w = 0.0
learning_rate = 0.1

for step in range(10):
    grad = gradient(w)
    w = w - learning_rate * grad
    print(
        "step:", step + 1,
        "weight:", round(w, 4),
        "loss:", round(loss(w), 6)
    )
~~~

What each line does:
- loss(w): calculates how far the current parameter is from the target minimum.
- gradient(w): calculates the derivative at the current parameter.
- learning_rate: chooses the update size.
- w = w - learning_rate * grad: applies one gradient-descent update.
- range(10): repeats the update ten times.

Expected behaviour:
- Starting weight is 0.
- The weight moves toward 3.
- The loss becomes smaller.
- It approaches 3 but does not reach it in a finite number of these updates.

## 19. What is the chain rule?

The chain rule is used when one function is inside another function.

Example:

    a = x * x
    y = 3 * a

Since a depends on x, y also depends on x.

Substitute a:

    y = 3 * x * x
      = 3*x^2

Therefore:

    dy/dx = 6*x

The chain rule says:

    dy/dx = (dy/da) * (da/dx)

Calculate each part:

    dy/da = 3
    da/dx = 2*x

Therefore:

    dy/dx = 3 * 2*x
          = 6*x

This is the core idea behind backpropagation in neural networks.

![Chain rule flow diagram](images/chain-rule-flow.svg)

### Why does a neural network need the chain rule?

A neural network contains multiple layers. The output of one layer becomes the input to the next layer. The final loss depends indirectly on parameters in earlier layers.

The chain rule lets us calculate how the final loss changes when an earlier parameter changes.

During backpropagation, the network passes gradient information backward through its operations and calculates gradients for its parameters.

## 20. From gradient descent to neural-network training

A simplified neural-network training process:

1. Forward pass: input image moves through the network to produce predictions.
2. Loss calculation: compare predictions with ground-truth labels or masks.
3. Backward pass: use derivatives and the chain rule to calculate parameter gradients.
4. Optimizer step: update weights using those gradients.
5. Repeat for more batches and epochs.

A common PyTorch pattern:

~~~python
import torch
import torch.nn as nn

# Simple model: one input feature, one output.
model = nn.Linear(1, 1)

# Example input and target.
x = torch.tensor([[2.0]])
target = torch.tensor([[6.0]])

# Loss function and optimizer.
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# 1. Clear old gradients.
optimizer.zero_grad()

# 2. Forward pass.
prediction = model(x)

# 3. Calculate loss.
loss = criterion(prediction, target)

# 4. Calculate gradients using backpropagation.
loss.backward()

# 5. Update model parameters.
optimizer.step()

print("Prediction:", prediction.item())
print("Loss:", loss.item())
~~~

Important functions:

| Function | Purpose |
|---|---|
| nn.Linear(1, 1) | Creates a trainable linear layer |
| nn.MSELoss() | Calculates squared-error loss |
| torch.optim.SGD(...) | Creates a gradient-descent optimizer |
| optimizer.zero_grad() | Clears gradients from the previous update |
| model(x) | Runs the forward pass |
| loss.backward() | Calculates gradients using autograd |
| optimizer.step() | Updates parameters using gradients |
| loss.item() | Converts a one-value tensor into a Python number |

The initial prediction and loss depend on the model's randomly initialized parameters. This example demonstrates one training step, not a fully trained model.

## 21. Numerical gradient checking

When writing custom mathematical operations, it is useful to check whether the derivative is correct.

We can approximate the derivative with a small positive and negative change:

    numerical_gradient =
        [f(x + h) - f(x - h)] / (2 * h)

This is called the central-difference approximation.

~~~python
def loss(w):
    return (w - 3) ** 2

def analytical_gradient(w):
    return 2 * (w - 3)

def numerical_gradient(function, x, h=1e-5):
    return (function(x + h) - function(x - h)) / (2 * h)

x = 2.0

print("Analytical:", analytical_gradient(x))
print("Numerical:", numerical_gradient(loss, x))
~~~

Expected output is approximately:

~~~text
Analytical: -2.0
Numerical: -2.000000000...
~~~

The two values should be very close. Small differences are expected due to numerical approximation and floating-point precision.

## 22. Common mistakes

1. **Forgetting the negative sign in gradient descent:** the usual update is old weight minus learning rate times gradient.
2. **Using an excessive learning rate:** updates can jump over the minimum and diverge.
3. **Thinking a derivative is always positive:** derivatives can be negative, positive or zero.
4. **Confusing derivative with gradient:** derivative usually refers to one input; gradient collects partial derivatives for multiple inputs.
5. **Forgetting to hold other variables fixed:** this is essential when calculating a partial derivative.
6. **Assuming every zero gradient is a minimum:** it can also be a maximum or another flat point.
7. **Not clearing PyTorch gradients:** gradients accumulate by default, so training loops normally call optimizer.zero_grad() before a new backward pass.
8. **Updating weights before calculating gradients:** the usual order is forward pass, loss, backward pass, optimizer step.
9. **Using the test set to tune training:** keep test data separate for final evaluation.
10. **Confusing training and inference:** gradient-based parameter updates happen during training; ordinary inference does not need weight updates.

## 23. Assignments with complete solutions

### Assignment 1 — differentiate simple functions

Find each derivative.

A:

    f(x) = x^2
    f'(x) = 2*x

B:

    f(x) = 3*x + 2
    f'(x) = 3

C:

    f(x) = x^3
    f'(x) = 3*x^2

D:

    f(x) = 4*x^2 + 5*x + 9
    f'(x) = 8*x + 5

### Assignment 2 — calculate a derivative at a point

Given:

    f(x) = x^2 + 3*x

Find the derivative at x = 2.

Solution:

    f'(x) = 2*x + 3
    f'(2) = 2*2 + 3
          = 7

### Assignment 3 — perform one gradient-descent step

Given:

    loss(w) = w^2
    w = 4
    learning_rate = 0.1

Find the next weight.

Solution:

    gradient(w) = 2*w
                = 8

    new_w = 4 - (0.1 * 8)
          = 3.2

Python:

~~~python
w = 4.0
learning_rate = 0.1

gradient = 2 * w
w = w - learning_rate * gradient

print(w)
~~~

Output:

~~~text
3.2
~~~

### Assignment 4 — perform three steps

Given:

    loss(w) = (w - 4)^2
    gradient(w) = 2*(w - 4)
    starting w = 0
    learning rate = 0.1

Solution:

Step 1:

    gradient = 2*(0 - 4) = -8
    new w = 0 - 0.1*(-8) = 0.8

Step 2:

    gradient = 2*(0.8 - 4) = -6.4
    new w = 0.8 - 0.1*(-6.4) = 1.44

Step 3:

    gradient = 2*(1.44 - 4) = -5.12
    new w = 1.44 - 0.1*(-5.12) = 1.952

The weight moves toward 4.

### Assignment 5 — implement the loop

~~~python
def loss(w):
    return (w - 4) ** 2

def gradient(w):
    return 2 * (w - 4)

w = 0.0
lr = 0.1

for step in range(3):
    w = w - lr * gradient(w)
    print("step:", step + 1, "weight:", w, "loss:", loss(w))
~~~

Expected weights:

~~~text
step: 1 weight: 0.8 loss: 10.24
step: 2 weight: 1.44 loss: 6.5536
step: 3 weight: 1.952 loss: 4.194304
~~~

### Assignment 6 — change the learning rate

Use:

    loss(w) = w^2
    starting w = 3
    gradient(w) = 2*w

Calculate one update for learning rates 0.01, 0.1 and 1.1.

Solution:

| Learning rate | New weight |
|---:|---:|
| 0.01 | 2.94 |
| 0.1 | 2.4 |
| 1.1 | -3.6 |

The last update overshoots the minimum at zero. For this function, repeatedly using 1.1 causes divergence.

### Assignment 7 — partial derivatives

Given:

    f(x, y) = x^2 + 3*y

Find both partial derivatives.

Solution:

    df/dx = 2*x
    df/dy = 3

At x = 2 and y = 4:

    df/dx = 4
    df/dy = 3

### Assignment 8 — numerical gradient check

~~~python
def f(x):
    return x ** 2

def numerical_gradient(function, x, h=1e-5):
    return (function(x + h) - function(x - h)) / (2 * h)

print(numerical_gradient(f, 3.0))
print(2 * 3.0)
~~~

Both outputs should be close to 6.

## 24. Interview questions and answers

**Q1. What is a derivative?**  
The instantaneous rate of change of a function with respect to its input.

**Q2. What does the derivative represent geometrically?**  
The slope of the tangent line at a point on the function.

**Q3. What is a partial derivative?**  
The derivative with respect to one variable while holding other variables fixed.

**Q4. What is a gradient?**  
A vector containing all partial derivatives of a function.

**Q5. What is gradient descent?**  
An iterative optimization algorithm that updates parameters opposite the gradient to reduce loss.

**Q6. Why do we subtract the gradient?**  
The gradient points toward the steepest local increase. Subtracting it moves in the opposite direction.

**Q7. What is learning rate?**  
A parameter that controls the size of each gradient-descent update.

**Q8. What happens if the learning rate is too high?**  
Updates may overshoot, oscillate or diverge.

**Q9. What is the chain rule?**  
A rule for differentiating composed functions. It multiplies the derivative of the outer function by the derivative of the inner function.

**Q10. What is backpropagation?**  
An algorithm that applies the chain rule to calculate gradients of a neural network's loss with respect to its parameters.

**Q11. What is a loss function?**  
A function that measures the difference between a model's prediction and the target.

**Q12. What is a local minimum?**  
A point whose function value is no greater than nearby points.

**Q13. What is a gradient check?**  
Comparing an analytical derivative with a numerical finite-difference approximation.

**Q14. Why does PyTorch need zero_grad()?**  
PyTorch accumulates gradients by default. Clearing them prevents unintended accumulation across training steps.

**Q15. Does inference need gradient descent?**  
Ordinary inference uses the learned parameters to make predictions. It does not update those parameters.

## 25. Day 5 revision sheet — formulas in plain text

Keep this section as a quick reference. These formulas use ordinary text and should be readable without mathematical rendering support.

| Concept | Readable formula |
|---|---|
| Derivative of x^n | n * x^(n-1) |
| Derivative of constant c | 0 |
| Derivative of c*x | c |
| Derivative of x^2 | 2*x |
| Derivative of x^3 | 3*x^2 |
| Partial derivative | Change one variable; hold others fixed |
| Gradient | [df/dx1, df/dx2, ..., df/dxn] |
| Gradient descent | new_weight = old_weight - learning_rate * gradient |
| Central difference | [f(x+h) - f(x-h)] / (2*h) |
| Chain rule | dy/dx = (dy/du) * (du/dx) |

### One complete gradient-descent calculation to remember

    loss(w) = w^2
    gradient(w) = 2*w

    old_weight = 3
    learning_rate = 0.1
    gradient = 2*3 = 6

    new_weight = 3 - (0.1*6)
               = 2.4

    old_loss = 3^2 = 9
    new_loss = 2.4^2 = 5.76

    Loss decreased from 9 to 5.76.

### Completion checklist

- [ ] I can explain what a function is.
- [ ] I understand a derivative as a rate of change and slope.
- [ ] I can differentiate x^2, x^3 and simple polynomial functions.
- [ ] I understand partial derivatives.
- [ ] I can explain a gradient as a vector of partial derivatives.
- [ ] I can calculate one gradient-descent update by hand.
- [ ] I understand why the learning rate matters.
- [ ] I can explain the chain rule and its role in backpropagation.
- [ ] I understand the PyTorch order: zero gradients, forward, loss, backward, optimizer step.
- [ ] I can explain why inference normally does not update model weights.

**Next lesson:** Day 6 — continue the Math + Python foundations.
