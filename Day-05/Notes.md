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
