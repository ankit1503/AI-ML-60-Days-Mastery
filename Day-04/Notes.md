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


---

# Day 4 — Probability and Statistics: Complete Guided Lesson

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

**Goal:** Learn how to summarize data, reason about uncertainty, and evaluate model predictions. These ideas are useful when inspecting image datasets, training classifiers, and checking segmentation masks.

## Lesson map

1. Statistics and probability
2. Population, sample, and data types
3. Mean, median, and mode
4. Range, variance, and standard deviation
5. Percentiles and outliers
6. Probability, events, and sample spaces
7. Conditional probability and independence
8. Bayes' theorem
9. Random variables and distributions
10. Bernoulli, binomial, and normal distributions
11. Sampling and the central limit theorem
12. Class imbalance and evaluation metrics
13. Python and NumPy function guide
14. Practical labs
15. Assignments with complete solutions
16. Debugging and interview preparation

---

## 1. Statistics and probability

Imagine you have 1,000 photographs and want to train a model to identify dogs.

You need to answer questions such as:
- How many images contain dogs?
- What is the average image brightness?
- Are most images bright or dark?
- How likely is a randomly selected image to contain a dog?
- When the model says an image contains a dog, how often is it correct?

**Statistics** is the process of collecting, organizing, summarizing, and interpreting observed data.

**Probability** is a mathematical way to describe uncertainty about possible outcomes.

| Statistics | Probability |
|---|---|
| Summarizes observed data | Describes uncertain outcomes |
| What happened in the data? | How likely is an event? |
| 30 of 100 images contain dogs | Chance of selecting a dog image is 30% |

Machine learning uses both. Statistics helps us understand our dataset. Probability helps us reason about predictions, uncertainty, and errors.

## 2. Population, sample, and data types

### Population

A population is the complete group we want to understand. For example, every image that could be used in a particular product-recognition project.

### Sample

A sample is a smaller group selected from that population. For example, 500 images selected from 100,000 images.

We use samples because processing the entire population can be expensive or impossible.

### Why sample quality matters

Suppose 90% of all product images show normal products and 10% show defective products. If you select images only from a folder containing normal products, your sample is biased. It does not represent the real dataset.

### Types of data

- Numerical: measurements such as image width, brightness, or confidence score.
- Categorical: labels such as cat, dog, car, or background.
- Discrete: countable values, such as number of objects in an image.
- Continuous: measurements that can take many values, such as temperature.

A class label is categorical. A model confidence score is numerical.

## 3. Mean, median, and mode

These are measures of central tendency. They describe the centre or typical value of a dataset.

Use this dataset:

    [2, 4, 4, 6, 9]

### 3.1 Mean — arithmetic average

Add all values and divide by the number of values.

\[
Mean=\frac{Sum\ of\ values}{Number\ of\ values}
\]

Calculation:

\[
\frac{2+4+4+6+9}{5}=\frac{25}{5}=5
\]

The mean is 5.

Python:

~~~python
values = [2, 4, 4, 6, 9]
mean_value = sum(values) / len(values)
print(mean_value)
~~~

Output:

~~~text
5.0
~~~

### 3.2 Median — middle value

The median is the middle value after sorting.

For [2, 4, 4, 6, 9], the median is 4.

If there are an even number of values, average the two middle values.

Example: [2, 4, 6, 10]. The middle values are 4 and 6.

\[
Median=\frac{4+6}{2}=5
\]

Python:

~~~python
values = sorted([2, 4, 6, 10])
middle = len(values) // 2
median_value = (values[middle - 1] + values[middle]) / 2
print(median_value)
~~~

Output: 5.0

### 3.3 Mode — most frequent value

The mode is the value that appears most often.

For [2, 4, 4, 6, 9], the mode is 4.

~~~python
from collections import Counter

values = [2, 4, 4, 6, 9]
print(Counter(values).most_common(1))
~~~

Output:

~~~text
[(4, 2)]
~~~

This means 4 occurred twice.

### When should you use each?

- Mean: useful when values are reasonably balanced and extreme values do not dominate.
- Median: useful when data contains unusually high or low values.
- Mode: useful when you want the most common category or value.

Example: salaries [20,000, 22,000, 24,000, 25,000, 500,000]. The mean is 118,200, but the median is 24,000. The unusually large salary pulls the mean upward. The median better represents a typical salary here.

## 4. Range, variance, and standard deviation

The mean tells us the centre. It does not tell us whether values are close together or spread far apart.

Compare:

- Dataset A: [4, 5, 5, 5, 6]
- Dataset B: [0, 2, 5, 8, 10]

Both have mean 5, but Dataset B is more spread out.

### 4.1 Range

Range is the largest value minus the smallest value.

\[
Range=Maximum-Minimum
\]

Dataset A: 6 − 4 = 2.  
Dataset B: 10 − 0 = 10.

### 4.2 Variance

Variance measures the average squared distance from the mean.

Calculate it for [2, 4, 6].

**Step 1 — Mean**

\[
(2+4+6)/3=4
\]

**Step 2 — Subtract the mean**

| Value | Value minus mean |
|---:|---:|
| 2 | -2 |
| 4 | 0 |
| 6 | 2 |

**Step 3 — Square the differences**

| Difference | Squared difference |
|---:|---:|
| -2 | 4 |
| 0 | 0 |
| 2 | 4 |

**Step 4 — Average the squared differences**

\[
Population\ variance=\frac{4+0+4}{3}=\frac{8}{3}\approx2.667
\]

Squaring prevents positive and negative differences from cancelling.

### Population variance vs sample variance

- Population variance divides by N when the values represent the entire population of interest.
- Sample variance divides by N−1 when the values are a sample used to estimate population variability.

For [2, 4, 6]:

\[
Population\ variance=8/3\approx2.667
\]

\[
Sample\ variance=8/2=4
\]

NumPy uses population variance by default. Use ddof=1 for the usual sample variance estimate.

~~~python
import numpy as np

values = np.array([2, 4, 6], dtype=float)

print(np.var(values))
print(np.var(values, ddof=1))
~~~

Output:

~~~text
2.6666666666666665
4.0
~~~

### 4.3 Standard deviation

Standard deviation is the square root of variance.

\[
Standard\ deviation=\sqrt{Variance}
\]

For population variance 2.667:

\[
\sqrt{2.667}\approx1.633
\]

Variance is measured in squared units. Standard deviation returns to the original unit, so it is often easier to interpret.

~~~python
import numpy as np

values = np.array([2, 4, 6], dtype=float)
print(np.std(values))
print(np.std(values, ddof=1))
~~~

Output is approximately:

~~~text
1.632993161855452
2.0
~~~

Remember: NumPy uses ddof=0 by default. Use ddof=1 for sample standard deviation.

## 5. Percentiles, quartiles, and outliers

A percentile tells you the value below which a given percentage of observations falls.

For example, the 90th percentile is a value at or below which approximately 90% of observations lie, according to the chosen percentile convention.

Quartiles divide ordered data into four parts:
- Q1: 25th percentile.
- Q2: 50th percentile, the median.
- Q3: 75th percentile.

Interquartile range:

\[
IQR=Q3-Q1
\]

A common rule flags a value as a potential outlier if it is below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR.

This is a flag, not proof of an error. An unusually bright image may be valid.

~~~python
import numpy as np

values = np.array([2, 3, 4, 5, 6, 7, 8, 30])

q1 = np.percentile(values, 25)
q2 = np.percentile(values, 50)
q3 = np.percentile(values, 75)
iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

print(q1, q2, q3, iqr)
print("Bounds:", lower, upper)
print("Potential outliers:", values[(values < lower) | (values > upper)])
~~~

Expected values using NumPy's default percentile method:
- Q1 = 3.75
- Median = 5.5
- Q3 = 7.25
- IQR = 3.5
- Bounds = -1.5 and 12.5
- Potential outlier = 30

## 6. Probability and random experiments

A random experiment is a process whose outcome is uncertain before it happens.

Examples:
- Tossing a coin.
- Rolling a die.
- Selecting an image randomly.
- Checking whether a model prediction is correct.

An outcome is one possible result. A sample space is the set of all possible outcomes.

Fair coin:

\[
S=\{Heads,Tails\}
\]

Fair six-sided die:

\[
S=\{1,2,3,4,5,6\}
\]

For equally likely outcomes:

\[
P(A)=\frac{Favourable\ outcomes}{Total\ outcomes}
\]

Probability of an even result on a fair die:

Favourable outcomes are 2, 4, 6. There are 3 out of 6.

\[
P(Even)=3/6=0.5=50\%
\]

### Probability properties

- Probability is between 0 and 1.
- 0 means impossible under the model.
- 1 means certain under the model.
- Probabilities of all mutually exclusive outcomes in a complete sample space add to 1.

## 7. Events: complement, union, and intersection

An event is a set of outcomes we care about.

For a die:
- A = even number = {2, 4, 6}
- B = number greater than 3 = {4, 5, 6}

### 7.1 Complement

The complement means the event does not happen.

\[
P(A^c)=1-P(A)
\]

If the chance of an even result is 0.5, the chance of an odd result is also 0.5.

### 7.2 Intersection — A and B

Intersection means both events happen.

\[
A\cap B=\{4,6\}
\]

\[
P(A\cap B)=2/6=1/3
\]

### 7.3 Union — A or B

Union means A happens, B happens, or both happen.

\[
P(A\cup B)=P(A)+P(B)-P(A\cap B)
\]

For this example:

\[
3/6+3/6-2/6=4/6
\]

We subtract the intersection because 4 and 6 were counted twice when adding A and B.

## 8. Conditional probability and independence

### 8.1 Conditional probability

Conditional probability answers: what is the probability of A when we already know B happened?

\[
P(A\mid B)=\frac{P(A\cap B)}{P(B)}
\]

This requires P(B) greater than zero.

Example with 100 images:
- 40 contain a dog.
- 30 contain a cat.
- 10 contain both.

Let A = contains a dog, and B = contains a cat.

If we know an image contains a cat, we consider only the 30 cat images. Ten of those also contain a dog.

\[
P(Dog\mid Cat)=10/30=1/3\approx0.333
\]

The denominator is 30, not 100, because we are considering only the group where B is true.

### 8.2 Independence

Two events are independent when knowing one happened does not change the probability of the other.

For independent A and B:

\[
P(A\cap B)=P(A)P(B)
\]

Example: two separate fair coin tosses. The first toss does not affect the second.

\[
P(Heads\ on\ both)=0.5\times0.5=0.25
\]

Do not confuse independent with mutually exclusive:
- Independent: one event does not change the probability of the other.
- Mutually exclusive: the events cannot happen together.

Getting heads and tails on the same single coin toss are mutually exclusive, not independent.

## 9. Bayes' theorem

Bayes' theorem updates a probability after receiving evidence.

\[
P(A\mid B)=\frac{P(B\mid A)P(A)}{P(B)}
\]

Where:
- P(A): prior probability.
- P(B given A): likelihood of the evidence if A is true.
- P(B): overall probability of the evidence.
- P(A given B): updated probability after seeing the evidence.

### Worked example: rare defect detector

Suppose:
- 1% of products have a defect.
- The detector flags 90% of defective products.
- It incorrectly flags 5% of non-defective products.

Question: if the detector flags a product, what is the probability that the product is actually defective?

Let D = defective, F = flagged.

\[
P(D)=0.01
\]

\[
P(F\mid D)=0.90
\]

\[
P(F\mid D^c)=0.05
\]

First calculate the overall probability of a flag:

\[
P(F)=0.90(0.01)+0.05(0.99)
\]

\[
P(F)=0.009+0.0495=0.0585
\]

Now use Bayes' theorem:

\[
P(D\mid F)=\frac{0.90(0.01)}{0.0585}
\]

\[
P(D\mid F)\approx0.1538=15.38\%
\]

Even though the detector catches 90% of defective products, only about 15.38% of flagged products are actually defective in this example.

### Understand it with 10,000 products

| Group | Number |
|---|---:|
| Defective products (1%) | 100 |
| Correctly flagged (90% of 100) | 90 |
| Non-defective products | 9,900 |
| Incorrectly flagged (5% of 9,900) | 495 |
| All flagged products | 585 |
| Actually defective among flagged | 90 |

\[
90/585\approx15.38\%
\]

This shows why false-positive rate and the frequency of the target class both matter.

## 10. Random variables and probability distributions

A random variable assigns a number to each outcome of a random experiment.

For a coin toss:
- X = 1 if heads.
- X = 0 if tails.

X is a random variable.

A probability distribution describes the probabilities of possible values.

| X | Probability |
|---:|---:|
| 0 | 0.5 |
| 1 | 0.5 |

The probabilities add up to 1.

### Expected value

Expected value is the probability-weighted average of possible values. It describes the long-run average over repeated experiments.

\[
E[X]=\sum_x xP(X=x)
\]

For a fair coin:

\[
E[X]=0(0.5)+1(0.5)=0.5
\]

A single toss is either 0 or 1, not 0.5. The average over many tosses approaches 0.5.

## 11. Important probability distributions

### 11.1 Bernoulli distribution

A Bernoulli random variable has two outcomes, often 0 and 1.

Example: 1 means a prediction is correct; 0 means it is incorrect.

\[
P(X=1)=p,\quad P(X=0)=1-p
\]

### 11.2 Binomial distribution

A binomial random variable counts successes in a fixed number of independent Bernoulli trials, each with the same success probability.

Example: toss a fair coin 10 times. Let X be the number of heads.

- n = 10 trials.
- p = 0.5 chance of heads.

Expected number of heads:

\[
E[X]=np=10(0.5)=5
\]

Variance:

\[
Var(X)=np(1-p)=10(0.5)(0.5)=2.5
\]

Simulate:

~~~python
import numpy as np

rng = np.random.default_rng(42)
results = rng.binomial(n=1, p=0.5, size=10)
print(results)
print("Number of heads:", results.sum())
~~~

The exact sequence depends on the random generator implementation. The sum is between 0 and 10.

### 11.3 Normal distribution

The normal distribution is a symmetric, bell-shaped distribution.

It is described by:
- Mean: centre.
- Standard deviation: spread.

For a normal distribution:
- About 68% of values lie within 1 standard deviation of the mean.
- About 95% lie within 2 standard deviations.
- About 99.7% lie within 3 standard deviations.

This is the 68–95–99.7 rule.

Example: if brightness approximately follows a normal distribution with mean 100 and standard deviation 10:
- One-standard-deviation range: 90 to 110.
- Two-standard-deviation range: 80 to 120.

Real datasets are not automatically normally distributed. Inspect the data instead of assuming a bell curve.

## 12. Sampling and the central limit theorem

Sampling means selecting part of a population to study.

A random sample gives eligible items a known chance of selection. It reduces some forms of selection bias, but random samples can still differ from the population by chance.

### Sampling bias

Sampling bias occurs when the selection process systematically favours some observations.

Examples:
- Training a vision model mostly on images from one lighting condition.
- Evaluating a defect model only on easy examples.
- Using only high-resolution images when production also receives low-resolution images.

A model may look strong on a biased sample and perform poorly in real use.

### Train, validation, and test sets

- Training set: used to learn model parameters.
- Validation set: used to compare configurations and tune choices.
- Test set: held back for a final evaluation.

Avoid using test-set results to repeatedly tune the model. That makes the test set part of the development process and weakens its value as an independent evaluation.

### Central limit theorem — intuition

If we repeatedly draw sufficiently large independent samples from a population and calculate each sample's mean, the distribution of those sample means tends to become approximately normal under common conditions.

It does not say the original data itself must be normally distributed. It describes the distribution of sample means, subject to assumptions.

## 13. Class imbalance and why accuracy can mislead

Imagine 1,000 images:
- 990 have no defect.
- 10 contain a defect.

A model predicts no defect for every image. It gets 990 predictions correct.

\[
Accuracy=990/1000=99\%
\]

99% sounds excellent, but the model detects zero defects.

### Confusion matrix

| | Actual positive | Actual negative |
|---|---:|---:|
| Predicted positive | True positive (TP) | False positive (FP) |
| Predicted negative | False negative (FN) | True negative (TN) |

- TP: correctly identified positive.
- FP: predicted positive but actually negative.
- FN: missed a real positive.
- TN: correctly identified negative.

### Precision

Of everything predicted positive, how many were actually positive?

\[
Precision=\frac{TP}{TP+FP}
\]

### Recall

Of all actual positive examples, how many did the model find?

\[
Recall=\frac{TP}{TP+FN}
\]

### F1 score

F1 combines precision and recall using their harmonic mean.

\[
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
\]

### Worked example

Suppose TP=8, FP=2, FN=2, TN=88.

\[
Accuracy=(8+88)/100=96\%
\]

\[
Precision=8/(8+2)=80\%
\]

\[
Recall=8/(8+2)=80\%
\]

\[
F1=80\%
\]

These metrics answer different questions. Choose them based on the cost of false positives and false negatives.

### Connection to segmentation

In image segmentation, background pixels can greatly outnumber foreground pixels. A model that predicts background everywhere may achieve high pixel accuracy but produce a useless mask.

Intersection over Union (IoU) and Dice score are often more informative for segmentation. We will study these in more detail in the computer-vision section.

## 14. Python and NumPy function guide

Do not try to memorize every library function. Understand what common functions do, what they accept, and when they are useful.

### 14.1 Core Python functions

| Function | Purpose | Example |
|---|---|---|
| sum(x) | Adds values | sum([1, 2, 3]) gives 6 |
| len(x) | Counts items | len([1, 2]) gives 2 |
| min(x) | Smallest value | min([3, 1]) gives 1 |
| max(x) | Largest value | max([3, 1]) gives 3 |
| sorted(x) | Returns sorted list | sorted([3, 1]) gives [1, 3] |
| round(x, n) | Rounds a number | round(2.345, 2) gives 2.35 |
| abs(x) | Absolute value | abs(-4) gives 4 |

### 14.2 Python statistics module

~~~python
import statistics

values = [2, 4, 4, 6, 9]

print(statistics.mean(values))
print(statistics.median(values))
print(statistics.mode(values))
print(statistics.pvariance(values))
print(statistics.variance(values))
print(statistics.pstdev(values))
print(statistics.stdev(values))
~~~

Meaning:
- mean: arithmetic mean.
- median: middle value.
- mode: most frequent value.
- pvariance: population variance.
- variance: sample variance.
- pstdev: population standard deviation.
- stdev: sample standard deviation.

### 14.3 NumPy functions

| Function | Purpose |
|---|---|
| np.array() | Creates an array |
| np.mean() | Mean |
| np.median() | Median |
| np.average() | Weighted or ordinary average |
| np.var() | Variance |
| np.std() | Standard deviation |
| np.min() / np.max() | Minimum / maximum |
| np.ptp() | Range |
| np.percentile() | Percentile |
| np.quantile() | Quantile from 0 to 1 |
| np.sum() | Sum |
| np.unique() | Unique values |
| np.bincount() | Counts non-negative integer labels |
| np.random.default_rng() | Creates a random generator |

### 14.4 Random-number functions

Prefer NumPy's modern generator interface:

~~~python
import numpy as np

rng = np.random.default_rng(42)

print(rng.random(3))
print(rng.integers(1, 7, size=5))
print(rng.normal(0, 1, size=4))
print(rng.binomial(10, 0.5, size=3))
~~~

Useful methods:
- random(size): uniform values from 0 inclusive to 1 exclusive.
- integers(low, high, size): random integers; high is excluded.
- normal(loc, scale, size): normal samples with a mean and standard deviation.
- binomial(n, p, size): number of successes in n trials.
- choice(values, size, replace): randomly selects values.

A seed makes results repeatable for the same generator implementation and environment. The number 42 is not mathematically special.

### 14.5 NumPy axis — very important

Consider a matrix of marks for two students across three subjects.

~~~python
import numpy as np

scores = np.array([
    [80, 90, 70],
    [60, 75, 85]
])

print(scores.mean())
print(scores.mean(axis=0))
print(scores.mean(axis=1))
~~~

Output:

~~~text
76.66666666666667
[70.  82.5 77.5]
[80. 73.33333333]
~~~

Interpretation:
- No axis: one mean across all six values.
- axis=0: collapse rows; one mean for each column.
- axis=1: collapse columns; one mean for each row.

This is useful when analysing batches of images or model scores.

## 15. Practical lab 1 — inspect a dataset

Goal: calculate basic statistics and understand what they tell us.

~~~python
import numpy as np

image_brightness = np.array([40, 45, 50, 55, 60, 100])

print("Count:", len(image_brightness))
print("Mean:", np.mean(image_brightness))
print("Median:", np.median(image_brightness))
print("Minimum:", np.min(image_brightness))
print("Maximum:", np.max(image_brightness))
print("Range:", np.ptp(image_brightness))
print("Population variance:", np.var(image_brightness))
print("Population std:", np.std(image_brightness))
~~~

Expected output:

~~~text
Count: 6
Mean: 58.333333333333336
Median: 52.5
Minimum: 40
Maximum: 100
Range: 60
Population variance: 377.22222222222223
Population std: 19.422209...
~~~

Interpretation:
- The value 100 increases the mean.
- The median is less affected by this high value.
- The range is large because the maximum is far from the minimum.

## 16. Practical lab 2 — simulate coin tosses

~~~python
import numpy as np

rng = np.random.default_rng(7)

# 1 represents heads; 0 represents tails.
tosses = rng.integers(0, 2, size=1000)

heads = np.sum(tosses == 1)
tails = np.sum(tosses == 0)

print("Heads:", heads)
print("Tails:", tails)
print("Observed heads probability:", heads / len(tosses))
~~~

The exact counts depend on the random sequence. They should be reasonably close to 500 each, but they do not have to be equal.

Experiment with 10, 100, 1,000, and 100,000 tosses. The fraction of heads generally gets closer to 0.5 as the number of tosses grows, but it still fluctuates.

## 17. Practical lab 3 — inspect class imbalance

~~~python
import numpy as np

labels = np.array([0] * 990 + [1] * 10)

counts = np.bincount(labels)
total = len(labels)

print("Class 0 count:", counts[0])
print("Class 1 count:", counts[1])
print("Class 0 percentage:", counts[0] / total * 100)
print("Class 1 percentage:", counts[1] / total * 100)

# A model that predicts zero for every item:
predictions = np.zeros_like(labels)

accuracy = np.mean(predictions == labels)
print("Always-zero model accuracy:", accuracy * 100)
~~~

Expected output:

~~~text
Class 0 count: 990
Class 1 count: 10
Class 0 percentage: 99.0
Class 1 percentage: 1.0
Always-zero model accuracy: 99.0
~~~

The model has 99% accuracy but finds none of the positive examples.

## 18. Practical lab 4 — precision, recall, and F1

~~~python
tp = 8
fp = 2
fn = 2
tn = 88

accuracy = (tp + tn) / (tp + fp + fn + tn)
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)
~~~

Expected output:

~~~text
Accuracy: 0.96
Precision: 0.8
Recall: 0.8
F1: 0.8
~~~

In production code, protect calculations against zero denominators. Libraries such as scikit-learn provide established metric implementations and configurable handling for undefined cases.

## 19. Practical lab 5 — inspect a segmentation mask

A binary segmentation mask often uses 1 for foreground and 0 for background.

~~~python
import numpy as np

mask = np.array([
    [0, 0, 0, 0],
    [0, 1, 1, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 0]
])

foreground_pixels = np.sum(mask == 1)
background_pixels = np.sum(mask == 0)
total_pixels = mask.size

print("Foreground:", foreground_pixels)
print("Background:", background_pixels)
print("Foreground percentage:", foreground_pixels / total_pixels * 100)
~~~

Expected output:

~~~text
Foreground: 3
Background: 13
Foreground percentage: 18.75
~~~

Why this matters:
- A dataset may contain masks with almost no foreground pixels.
- Some images may have empty masks.
- Foreground/background imbalance can affect training and evaluation.
- Mask statistics help catch annotation and preprocessing problems.

Real segmentation masks can contain multiple classes, instance IDs, or probability values; this example is only a binary mask.

## 20. Assignments with complete solutions

Try each question before reading its solution. Run the code yourself and compare the output.

### Assignment 1 — mean, median, and range

Input: [10, 20, 20, 30, 70].

Solution:

~~~python
import numpy as np

values = np.array([10, 20, 20, 30, 70])

print("Mean:", np.mean(values))
print("Median:", np.median(values))
print("Range:", np.ptp(values))
~~~

Output:

~~~text
Mean: 30.0
Median: 20.0
Range: 60
~~~

### Assignment 2 — population vs sample variance

Input: [3, 5, 7].

Solution:

~~~python
import numpy as np

values = np.array([3, 5, 7], dtype=float)

print("Population variance:", np.var(values))
print("Sample variance:", np.var(values, ddof=1))
~~~

Output:

~~~text
Population variance: 2.6666666666666665
Sample variance: 4.0
~~~

### Assignment 3 — implement a class-balance function

Write a function that accepts binary labels and returns the percentage of positive labels. Reject empty input and labels other than 0 and 1.

Solution:

~~~python
def positive_percentage(labels):
    if len(labels) == 0:
        raise ValueError("labels must not be empty")

    if any(label not in (0, 1) for label in labels):
        raise ValueError("labels must contain only 0 and 1")

    return sum(labels) / len(labels) * 100


print(positive_percentage([0, 1, 0, 0, 1]))
~~~

Output: 40.0

### Assignment 4 — conditional probability

In a dataset of 200 images:
- 80 contain a person.
- 50 contain a bicycle.
- 20 contain both.

Find the probability that an image contains a person given that it contains a bicycle.

Solution:

\[
P(Person\mid Bicycle)=20/50=0.4=40\%
\]

### Assignment 5 — Bayes' theorem

A condition affects 2% of a population. A test:
- Is positive for 95% of people who have the condition.
- Is positive for 10% of people who do not have it.

Find the probability that a person has the condition given a positive test.

Solution:

\[
P(C)=0.02,\quad P(+\mid C)=0.95
\]

\[
P(+\mid C^c)=0.10
\]

\[
P(+)=0.95(0.02)+0.10(0.98)=0.117
\]

\[
P(C\mid +)=\frac{0.95(0.02)}{0.117}\approx0.1624
\]

Answer: approximately 16.24%.

### Assignment 6 — simulate a die

Simulate 10,000 rolls of a fair six-sided die and estimate the probability of rolling a 6.

Solution:

~~~python
import numpy as np

rng = np.random.default_rng(123)
rolls = rng.integers(1, 7, size=10_000)

estimated_probability = np.mean(rolls == 6)
print(estimated_probability)
~~~

The result should be near 1/6, or approximately 0.1667, but random variation means it may not be exact.

### Assignment 7 — confusion-matrix metrics

Given TP=45, FP=5, FN=15, TN=135, calculate accuracy, precision, recall, and F1.

Solution:

~~~python
tp, fp, fn, tn = 45, 5, 15, 135

accuracy = (tp + tn) / (tp + fp + fn + tn)
precision = tp / (tp + fp)
recall = tp / (tp + fn)
f1 = 2 * precision * recall / (precision + recall)

print(accuracy, precision, recall, f1)
~~~

Output:

~~~text
0.9 0.9 0.75 0.8181818181818182
~~~

### Assignment 8 — foreground percentage in a mask

A 10×10 binary mask has 15 foreground pixels. Calculate the foreground percentage.

Solution:

\[
15/100\times100=15\%
\]

~~~python
import numpy as np

mask = np.zeros((10, 10), dtype=np.uint8)
mask.flat[:15] = 1

percentage = np.mean(mask == 1) * 100
print(percentage)
~~~

Output: 15.0

### Assignment 9 — understand axis

Given:

~~~python
import numpy as np
x = np.array([[1, 2, 3], [4, 5, 6]])
~~~

Find the mean across all values, each column, and each row.

Solution:

~~~python
print(x.mean())
print(x.mean(axis=0))
print(x.mean(axis=1))
~~~

Output:

~~~text
3.5
[2.5 3.5 4.5]
[2. 5.]
~~~

### Assignment 10 — identify the metric problem

A model has 98% accuracy on a dataset where only 2% of examples are positive. What should you inspect next?

Solution: inspect the confusion matrix, precision, recall, and F1. Depending on the task, inspect PR-AUC too. Accuracy alone cannot tell you whether the model detects the rare positive class. Consider the cost of false negatives and false positives.

## 21. Common mistakes and debugging

1. **Wrong variance formula:** np.var(x) is population variance by default. Use ddof=1 for the sample estimate.
2. **Mean dominated by outliers:** compare mean with median and inspect the distribution.
3. **Wrong conditional-probability denominator:** in P(A given B), the known group B is the denominator.
4. **Reversing conditional probabilities:** P(A given B) and P(B given A) are generally different.
5. **Assuming independence:** independence must be justified; it is not automatic.
6. **Treating probability as a guarantee:** 90% probability does not mean every group of ten trials has exactly nine successes.
7. **Assuming normality:** inspect data rather than assuming a bell curve.
8. **Using accuracy alone:** inspect class-wise metrics on imbalanced data.
9. **Ignoring empty arrays:** define how functions should behave when there are no values.
10. **Unintended integer types:** use floating-point values when decimal calculations are needed.
11. **Misreading NumPy axis:** write down which dimension is being collapsed.
12. **Data leakage:** do not use test-set information to tune the model.

## 22. Interview questions and answers

**Q1. What is the difference between probability and statistics?**  
Probability models uncertainty in possible outcomes. Statistics summarizes and draws conclusions from observed data.

**Q2. What is the difference between population and sample?**  
Population is the full group of interest. A sample is a subset used to learn about that group.

**Q3. Mean vs median?**  
Mean is the arithmetic average. Median is the middle sorted value and is less sensitive to extreme values.

**Q4. What is mode?**  
The most frequently occurring value or category.

**Q5. What is variance?**  
The average squared deviation from the mean, with the denominator chosen for population or sample context.

**Q6. What is standard deviation?**  
The square root of variance, expressed in the original units.

**Q7. Why does sample variance use N−1?**  
The sample mean is estimated from the same sample, which uses one degree of freedom. The N−1 denominator corrects the downward bias of the usual sample variance estimate under standard assumptions.

**Q8. What is conditional probability?**  
The probability of an event when another event is known to have occurred.

**Q9. What is Bayes' theorem used for?**  
Updating a probability after observing evidence.

**Q10. What does independence mean?**  
Knowing that one event occurred does not change the probability of the other.

**Q11. Independent vs mutually exclusive?**  
Independent events do not change each other's probabilities. Mutually exclusive events cannot occur together.

**Q12. What is a random variable?**  
A function that assigns a numerical value to each outcome of a random experiment.

**Q13. What is expected value?**  
The probability-weighted average of possible values; it describes the long-run average over repeated trials.

**Q14. What is a normal distribution?**  
A symmetric, bell-shaped probability distribution described by its mean and standard deviation.

**Q15. What is the central limit theorem?**  
Under common assumptions, the distribution of sample means approaches a normal distribution as sample size grows.

**Q16. Why can accuracy be misleading?**  
A model can predict only the majority class and still score highly when classes are imbalanced.

**Q17. Precision vs recall?**  
Precision measures how many predicted positives are correct. Recall measures how many actual positives are found.

**Q18. What is an outlier?**  
An observation unusually far from the rest of the data. It may be an error or a valid rare case.

**Q19. What is sampling bias?**  
A selection process that systematically makes the sample unrepresentative of the population.

**Q20. How does statistics help in image segmentation?**  
It helps inspect image distributions, mask sizes, foreground/background ratios, annotation quality, and evaluation results.

## 23. Day 4 mini-project — dataset health report

Build a small report for a segmentation dataset. In a real project, load each image and mask from disk. For now, use sample arrays to practise.

~~~python
import numpy as np

# Example foreground pixel counts from five masks.
foreground_counts = np.array([120, 90, 0, 250, 40])

# Each mask contains 1,000 pixels.
total_pixels = np.array([1000, 1000, 1000, 1000, 1000])

foreground_percentages = foreground_counts / total_pixels * 100
empty_masks = np.sum(foreground_counts == 0)

print("Number of masks:", len(foreground_counts))
print("Average foreground %:", foreground_percentages.mean())
print("Median foreground %:", np.median(foreground_percentages))
print("Smallest foreground %:", foreground_percentages.min())
print("Largest foreground %:", foreground_percentages.max())
print("Empty masks:", empty_masks)
~~~

Expected output:

~~~text
Number of masks: 5
Average foreground %: 10.0
Median foreground %: 9.0
Smallest foreground %: 0.0
Largest foreground %: 25.0
Empty masks: 1
~~~

Questions to investigate in a real dataset:
- Is an empty mask expected or an annotation error?
- Are some masks unusually small?
- Does the training set have a different foreground distribution from the test set?
- Are there images with no corresponding mask?

This kind of inspection should happen before training a model.

## 24. Day 4 revision sheet

| Concept | Remember |
|---|---|
| Mean | Sum divided by count |
| Median | Middle after sorting |
| Mode | Most frequent value |
| Range | Maximum minus minimum |
| Variance | Average squared deviation |
| Standard deviation | Square root of variance |
| Percentile | Position within a distribution |
| Probability | Numerical measure of uncertainty |
| Conditional probability | Probability given evidence |
| Independence | One event does not change the other's probability |
| Bayes' theorem | Update belief using evidence |
| Expected value | Probability-weighted average |
| Class imbalance | Classes have unequal frequencies |
| Precision | Correctness of positive predictions |
| Recall | Coverage of actual positives |
| F1 | Harmonic mean of precision and recall |

### Completion checklist

- [ ] I can explain statistics vs probability in my own words.
- [ ] I can calculate mean, median, mode, range, variance, and standard deviation.
- [ ] I understand population variance vs sample variance.
- [ ] I can explain conditional probability with a numerical example.
- [ ] I can solve a basic Bayes' theorem question.
- [ ] I understand Bernoulli, binomial, and normal distributions.
- [ ] I can explain why class imbalance makes accuracy misleading.
- [ ] I can calculate precision, recall, and F1.
- [ ] I can use NumPy mean, median, var, std, percentile, and bincount.
- [ ] I can inspect foreground/background balance in a segmentation mask.

**Self-assessment:** Try to answer the interview questions without looking. Aim to explain the Bayes example and class-imbalance example clearly. If those are confusing, repeat Sections 8, 9, and 13 before moving on.

**Next:** Day 5 — continue the Math + Python foundations in the 60-day roadmap.
