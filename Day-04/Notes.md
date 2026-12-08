# Day 04 — Probability and Statistics

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
Probability quantifies uncertainty. A random variable maps outcomes to numbers. Mean describes central tendency; variance measures spread. Conditional probability updates belief given evidence. A distribution describes possible values and their probabilities.

## 2. Worked example / key equation
P(A|B)=P(A∩B)/P(B). For values [2,4,6], mean=4 and population variance=((−2)²+0²+2²)/3=8/3.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import numpy as np
x = np.array([2, 4, 6])
print(x.mean())
print(x.var())
print(np.array([0.2, 0.3, 0.5]).sum())
```

## 4. Practical exercises
1. Compute mean, median, and variance for a small list
2. explain why a class imbalance changes the usefulness of accuracy
3. simulate 1000 coin flips.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is probability?**
A number from 0 to 1 quantifying event likelihood.

**Q2. What is a random variable?**
A variable whose value depends on a random outcome.

**Q3. Mean vs median?**
Mean is arithmetic average; median is middle sorted value.

**Q4. What is variance?**
Expected squared deviation from the mean.

**Q5. What is standard deviation?**
Square root of variance.

**Q6. What is conditional probability?**
Probability of an event given another event.

**Q7. What is Bayes' theorem?**
A rule to update probability using evidence.

**Q8. What is a distribution?**
A description of probabilities over possible values.

**Q9. What is class imbalance?**
Unequal class frequencies in a dataset.

**Q10. Why can accuracy mislead on imbalanced data?**
Predicting the majority class can score highly while missing minority examples.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 05 in the roadmap.


## Coding ladder: calculate statistics yourself

Start with a small list. First write the calculations using ordinary Python, then use NumPy to check your answer.

    numbers = [2, 4, 4, 10]
    mean_value = sum(numbers) / len(numbers)
    print(mean_value)  # 5.0

The mean is the total divided by the number of values.

Next, calculate the median. Sorting puts the values in order. With an even number of values, take the average of the two middle values.

    numbers = sorted([2, 4, 4, 10])
    middle = len(numbers) // 2
    median_value = (numbers[middle - 1] + numbers[middle]) / 2
    print(median_value)  # 4.0

Now use NumPy to verify:

    import numpy as np
    values = np.array([2, 4, 4, 10], dtype=float)
    print(np.mean(values))
    print(np.median(values))
    print(np.std(values))

**Extend it:** Write a function called class_balance that takes a list of 0/1 labels and returns the percentage of positive labels. Test it with an empty list and decide how your function should behave. A good solution should raise a clear ValueError for empty input and reject values other than 0 and 1.

**Why it matters:** Later you will use the same skill to inspect segmentation datasets—for example, how many images contain foreground masks and how many masks are almost empty.
