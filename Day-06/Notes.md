# Day 06 — Python, NumPy, Pandas, and Matplotlib

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
Python supplies readable control flow and functions. NumPy provides vectorized arrays; Pandas provides labeled tabular data; Matplotlib visualizes values. Vectorization avoids slow Python loops and expresses operations over whole arrays.

## 2. Worked example / key equation
For X with shape (n,d), X.mean(axis=0) computes one mean per feature; axis=1 computes one mean per row/sample.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
import numpy as np
import pandas as pd
X = np.array([[1., 10.], [3., 20.], [5., 30.]])
print(X.mean(axis=0))
df = pd.DataFrame(X, columns=['age', 'score'])
print(df.describe())
```

## 4. Practical exercises
1. Load a CSV with Pandas
2. inspect nulls and dtypes
3. normalize one numeric column
4. plot a histogram and a scatter plot.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is a Python list?**
An ordered mutable collection.

**Q2. What is a NumPy array?**
A typed multidimensional array supporting vectorized operations.

**Q3. What is vectorization?**
Applying operations to arrays without explicit Python loops.

**Q4. What is Pandas DataFrame?**
A labeled 2-D tabular data structure.

**Q5. How do you inspect missing values?**
Use isna().sum() on a DataFrame.

**Q6. What does axis=0 mean?**
Operate down rows, producing per-column results.

**Q7. What does axis=1 mean?**
Operate across columns, producing per-row results.

**Q8. Why use Matplotlib?**
To visualize distributions, trends, and model behavior.

**Q9. What is broadcasting?**
Automatic expansion of compatible dimensions in array operations.

**Q10. Why set random seeds?**
To improve experiment reproducibility.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 07 in the roadmap.


## Coding ladder: build a tiny dataset-inspection program

This is your first small data-engineering task. The goal is to load a table, inspect it, find missing information and summarize labels.

### Step A — Make a tiny table

    import pandas as pd

    records = [
        {"image": "a.jpg", "label": "cat", "width": 640},
        {"image": "b.jpg", "label": "dog", "width": 1280},
        {"image": "c.jpg", "label": "cat", "width": 800},
    ]
    df = pd.DataFrame(records)
    print(df.head())

### Step B — Ask useful questions

    print(df.shape)                 # rows and columns
    print(df.columns.tolist())      # column names
    print(df["label"].value_counts())
    print(df.isna().sum())

### Step C — Add a missing value and find it

    df.loc[1, "width"] = None
    print(df.isna().sum())

Do not immediately replace missing values with zero. First understand why they are missing and what zero would mean.

### Step D — Turn it into a reusable function

    def inspect_dataset(frame):
        required = {"image", "label"}
        missing_columns = required - set(frame.columns)
        if missing_columns:
            raise ValueError(f"Missing columns: {sorted(missing_columns)}")
        print("Rows and columns:", frame.shape)
        print("Label counts:\n", frame["label"].value_counts(dropna=False))
        print("Missing values:\n", frame.isna().sum())

    inspect_dataset(df)

### Step E — Add a chart

    import matplotlib.pyplot as plt
    counts = df["label"].value_counts()
    counts.plot(kind="bar")
    plt.xlabel("Label")
    plt.ylabel("Image count")
    plt.title("Dataset balance")
    plt.tight_layout()
    plt.show()

**Mini-project:** Make the program read a CSV path from the user, check that image and label columns exist, print label counts and report missing values. Then add a chart. This is the same basic workflow used to audit a real training dataset.


---

# Day 6 — Complete classroom lesson: Python, NumPy, Pandas and Matplotlib

> **GitHub formula compatibility:** This lesson uses plain-text equations such as \`mean = sum_of_values / number_of_values\` and \`normalized = (value - mean) / standard_deviation\`. These remain readable even when a Markdown viewer does not render LaTeX.

## 8. Why do we need these four tools?

Machine learning is not only about building a neural network. Before training, we need to collect, inspect, clean, transform and understand data.

Think about a project that segments objects in photos:

- Python lets us write the program and automate steps.
- NumPy lets us calculate efficiently on large arrays of numbers.
- Pandas lets us inspect a table containing image names, labels, dimensions and file paths.
- Matplotlib lets us draw charts and inspect images, distributions and training results.

![Dataset workflow](images/data-workflow.svg)

A typical workflow:

    Raw files / CSV
          |
          v
    Pandas: inspect and clean the table
          |
          v
    NumPy: perform numerical operations
          |
          v
    Matplotlib: visualize distributions and results
          |
          v
    Prepare data for machine learning

These tools are useful even when the final model is written in PyTorch or deployed in C++.

## 9. Python foundations you will use every day

Python is a programming language. It is popular in machine learning because its syntax is readable and its ecosystem has libraries for data processing, training and evaluation.

### 9.1 Variables

A variable is a name that refers to a value.

~~~python
age = 25
height = 1.75
person_name = "Ravi"
is_student = True

print(age)
print(height)
print(person_name)
print(is_student)
~~~

Output:

~~~text
25
1.75
Ravi
True
~~~

Common data types:

| Type | Example | Meaning |
|---|---|---|
| int | 25 | Whole number |
| float | 1.75 | Decimal number |
| str | "cat" | Text |
| bool | True | True or false |
| list | [1, 2, 3] | Ordered, mutable collection |
| tuple | (1, 2) | Ordered, immutable collection |
| dict | {"label": "cat"} | Key-value mapping |
| None | None | No value / missing value marker |

### 9.2 Lists

A list stores multiple values in order.

~~~python
scores = [70, 80, 90, 100]

print(scores[0])       # first item
print(scores[-1])      # last item
print(len(scores))     # number of items
print(scores[1:3])     # items at index 1 and 2
~~~

Output:

~~~text
70
100
4
[80, 90]
~~~

Python indexes start at zero. Therefore, the first item is at index 0, not index 1.

### 9.3 Dictionaries

A dictionary stores information using keys and values.

~~~python
image = {
    "file_name": "cat_001.jpg",
    "label": "cat",
    "width": 640,
    "height": 480
}

print(image["label"])
print(image["width"])
~~~

Output:

~~~text
cat
640
~~~

Dictionaries are useful for representing one data record.

### 9.4 Loops

A loop repeats a block of code.

~~~python
for number in [1, 2, 3]:
    print(number * 2)
~~~

Output:

~~~text
2
4
6
~~~

Use a loop when you need to perform a task for each item. Later, NumPy will let us replace many numerical loops with one array operation.

### 9.5 Functions

A function is a reusable block of code.

~~~python
def calculate_area(width, height):
    area = width * height
    return area

result = calculate_area(10, 5)
print(result)
~~~

Output:

~~~text
50
~~~

Understand the terms:

- \`def\`: starts a function definition.
- \`calculate_area\`: function name.
- \`width, height\`: input parameters.
- \`return\`: sends a result back to the caller.
- \`result\`: stores the returned value.

### 9.6 Exceptions and validation

Real data is messy. A robust program checks its inputs.

~~~python
def safe_divide(a, b):
    if b == 0:
        raise ValueError("The denominator cannot be zero")
    return a / b

print(safe_divide(10, 2))
~~~

Output:

~~~text
5.0
~~~

An exception communicates that an operation could not be completed normally. Do not silently hide data errors.

## 10. What is NumPy?

NumPy means **Numerical Python**. It provides a fast, typed, multidimensional array called an \`ndarray\`.

A NumPy array is useful when we need to perform mathematical operations on many values.

For example, an image with height 480 and width 640 can be represented as a two-dimensional array for grayscale, or a three-dimensional array for RGB.

### 10.1 Create a NumPy array

~~~python
import numpy as np

numbers = np.array([10, 20, 30, 40])

print(numbers)
print(type(numbers))
print(numbers.shape)
print(numbers.ndim)
print(numbers.dtype)
~~~

Output:

~~~text
[10 20 30 40]
<class 'numpy.ndarray'>
(4,)
1
int64
~~~

The exact integer dtype can vary by platform.

Important properties:

| Property | Meaning |
|---|---|
| \`shape\` | Size of each dimension |
| \`ndim\` | Number of dimensions |
| \`size\` | Total number of elements |
| \`dtype\` | Data type of array elements |

### 10.2 Create arrays in different ways

~~~python
import numpy as np

print(np.zeros((2, 3)))
print(np.ones((2, 3)))
print(np.arange(0, 10, 2))
print(np.linspace(0, 1, 5))
~~~

Output:

~~~text
[[0. 0. 0.]
 [0. 0. 0.]]

[[1. 1. 1.]
 [1. 1. 1.]]

[0 2 4 6 8]

[0.   0.25 0.5  0.75 1.  ]
~~~

What do these functions mean?

- \`np.zeros(shape)\`: creates an array filled with zero.
- \`np.ones(shape)\`: creates an array filled with one.
- \`np.arange(start, stop, step)\`: creates regularly spaced values; stop is excluded.
- \`np.linspace(start, stop, count)\`: creates a requested number of evenly spaced values, including endpoints by default.

### 10.3 Array shape

Consider:

~~~python
X = np.array([
    [1, 10],
    [2, 20],
    [3, 30]
])

print(X.shape)
print(X.ndim)
print(X.size)
~~~

Output:

~~~text
(3, 2)
2
6
~~~

Shape \`(3, 2)\` means:
- 3 rows.
- 2 columns.
- 6 values in total.

For machine-learning tabular data, a common convention is:

    X.shape = (number_of_samples, number_of_features)

For this example:

    X.shape = (3, 2)

There are three samples and two features per sample.

### 10.4 Indexing and slicing

~~~python
X = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

print(X[0, 0])
print(X[1, 2])
print(X[0])
print(X[:, 1])
print(X[0:2, 0:2])
~~~

Output:

~~~text
10
60
[10 20 30]
[20 50 80]
[[10 20]
 [40 50]]
~~~

Read the indexing carefully:

- \`X[0, 0]\`: row zero, column zero.
- \`X[1, 2]\`: row one, column two.
- \`X[0]\`: first row.
- \`X[:, 1]\`: all rows, second column.
- \`X[0:2, 0:2]\`: first two rows and first two columns.

The colon means “select all values along this dimension” when no range is specified.

## 11. NumPy vectorization — why it matters

Suppose we want to add 10 to every value in an array.

### Method 1: normal Python loop

~~~python
numbers = [2, 4, 6, 8]
result = []

for number in numbers:
    result.append(number + 10)

print(result)
~~~

Output:

~~~text
[12, 14, 16, 18]
~~~

### Method 2: NumPy vectorization

~~~python
import numpy as np

numbers = np.array([2, 4, 6, 8])
result = numbers + 10

print(result)
~~~

Output:

~~~text
[12 14 16 18]
~~~

![Vectorization illustration](images/vectorization.svg)

Vectorization means applying an operation to an entire array without writing an explicit Python loop for each element.

Why is it useful?

1. The code is shorter and often easier to read.
2. NumPy uses optimized low-level implementations.
3. It can be much faster for large numerical arrays.
4. It works naturally with images, features and tensors.

The exact speed improvement depends on the operation, array size, memory layout and hardware. Vectorization is not automatically faster for every tiny operation.

### 11.1 Element-wise operations

~~~python
a = np.array([1, 2, 3])
b = np.array([10, 20, 30])

print(a + b)
print(a - b)
print(a * b)
print(a / b)
print(a ** 2)
~~~

Output:

~~~text
[11 22 33]
[-9 -18 -27]
[10 40 90]
[0.1 0.1 0.1]
[1 4 9]
~~~

Important: \`a * b\` is element-wise multiplication. It is not matrix multiplication.

### 11.2 Aggregation functions

Aggregation means summarizing multiple values into one or more results.

~~~python
numbers = np.array([10, 20, 30, 40])

print(np.sum(numbers))
print(np.mean(numbers))
print(np.min(numbers))
print(np.max(numbers))
print(np.std(numbers))
~~~

Output:

~~~text
100
25.0
10
40
11.180339887...
~~~

The mean formula in plain text:

    mean = sum_of_all_values / number_of_values

For [10, 20, 30, 40]:

    mean = (10 + 20 + 30 + 40) / 4
         = 100 / 4
         = 25

The standard deviation describes how spread out values are around the mean.

For population data:

    population_variance
      = sum((value - mean)^2) / number_of_values

    population_standard_deviation
      = square_root(population_variance)

NumPy's \`np.std()\` uses population standard deviation by default, equivalent to \`ddof=0\`. For sample standard deviation, use \`ddof=1\`.

### 11.3 Understanding axis=0 and axis=1

This is one of the most important NumPy concepts.

Consider:

~~~python
X = np.array([
    [1, 10, 100],
    [2, 20, 200],
    [3, 30, 300]
])

print(X.mean(axis=0))
print(X.mean(axis=1))
~~~

Output:

~~~text
[  2.  20. 200.]
[ 37.  74. 111.]
~~~

Why?

For \`axis=0\`, NumPy collapses the row dimension and calculates one result for each column.

    column 1 mean = (1 + 2 + 3) / 3 = 2
    column 2 mean = (10 + 20 + 30) / 3 = 20
    column 3 mean = (100 + 200 + 300) / 3 = 200

For \`axis=1\`, NumPy collapses the column dimension and calculates one result for each row.

    row 1 mean = (1 + 10 + 100) / 3 = 37
    row 2 mean = (2 + 20 + 200) / 3 = 74
    row 3 mean = (3 + 30 + 300) / 3 = 111

![NumPy axis illustration](images/array-axis.svg)

Remember:

- \`axis=0\`: result for each column.
- \`axis=1\`: result for each row.

A useful way to think about axis is: the axis you specify is the dimension being reduced or collapsed.

### 11.4 Reshape and transpose

Reshape changes the dimensions while keeping the same sequence of elements.

~~~python
a = np.array([1, 2, 3, 4, 5, 6])

print(a.reshape(2, 3))
print(a.reshape(3, 2))
~~~

Output:

~~~text
[[1 2 3]
 [4 5 6]]

[[1 2]
 [3 4]
 [5 6]]
~~~

The total number of elements must remain the same.

    original size = 6
    2 * 3 = 6
    3 * 2 = 6

Transpose swaps rows and columns for a two-dimensional array.

~~~python
a = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

print(a.T)
~~~

Output:

~~~text
[[1 4]
 [2 5]
 [3 6]]
~~~

Reshape and transpose are different:
- Reshape changes how elements are arranged into dimensions.
- Transpose changes the order of axes.

### 11.5 Broadcasting

Broadcasting allows NumPy to perform operations between arrays with compatible shapes.

Example:

~~~python
X = np.array([
    [1, 2, 3],
    [4, 5, 6]
])

bias = np.array([10, 20, 30])

print(X + bias)
~~~

Output:

~~~text
[[11 22 33]
 [14 25 36]]
~~~

NumPy adds the bias vector to each row.

A simplified broadcasting rule:
- Compare shapes from the last dimension toward the first.
- Dimensions are compatible when they are equal, or one of them is 1.
- Missing leading dimensions are treated as 1.
- If a dimension pair is neither equal nor 1, broadcasting fails.

For example:

    (2, 3)
    (   3)
    -------
    (2, 3)   compatible

But:

    (2, 3)
    (2, 2)
    -------
    incompatible

You will see broadcasting frequently in neural-network layers, normalization and image preprocessing.

## 12. Working with image arrays using NumPy

A grayscale image can be represented as a two-dimensional array:

    image.shape = (height, width)

An RGB image can be represented as:

    image.shape = (height, width, channels)
    channels = 3

Example:

~~~python
import numpy as np

# A tiny 2x2 RGB image.
image = np.array([
    [[255, 0, 0], [0, 255, 0]],
    [[0, 0, 255], [255, 255, 255]]
], dtype=np.uint8)

print(image.shape)
print(image.dtype)
print(image[0, 0])
~~~

Output:

~~~text
(2, 2, 3)
uint8
[255   0   0]
~~~

The three values in one pixel represent red, green and blue channel intensities.

### 12.1 What is uint8?

An unsigned 8-bit integer can store values from 0 to 255.

Common image convention:

    black = 0
    white = 255

For RGB, each channel has a value in this range.

### 12.2 Convert image values to float

Neural networks commonly use floating-point inputs.

~~~python
image_float = image.astype(np.float32)
image_normalized = image_float / 255.0

print(image_normalized.dtype)
print(image_normalized.min())
print(image_normalized.max())
~~~

Output:

~~~text
float32
0.0
1.0
~~~

The simple normalization equation:

    normalized_pixel = original_pixel / 255.0

For example:

    original_pixel = 128
    normalized_pixel = 128 / 255
                     = approximately 0.502

This maps the usual 8-bit image range [0, 255] to [0, 1].

**Important:** A model may require additional preprocessing, such as channel-wise mean subtraction, standard-deviation scaling, a specific input resolution or a particular channel order. Always follow the model's preprocessing contract.

### 12.3 HWC and CHW

Image data can be stored with channels in different positions.

HWC means:

    Height, Width, Channels

Example:

    (480, 640, 3)

CHW means:

    Channels, Height, Width

Example:

    (3, 480, 640)

Convert HWC to CHW:

~~~python
chw_image = np.transpose(image, (2, 0, 1))
print(chw_image.shape)
~~~

For our tiny example:

~~~text
(3, 2, 2)
~~~

The values are not changed; the axes are reordered.

For a batch of images, a common PyTorch layout is:

    BCHW = Batch, Channels, Height, Width

Example:

    (8, 3, 224, 224)

This represents eight RGB images, each 224 by 224 pixels.

## 13. What is Pandas?

Pandas is a Python library for working with structured data, especially tables.

A table contains:
- Rows: individual records or samples.
- Columns: properties or features of those records.

For a segmentation dataset, a table might contain:

| image | label | width | height |
|---|---|---:|---:|
| cat_01.jpg | cat | 640 | 480 |
| dog_01.jpg | dog | 1280 | 720 |
| cat_02.jpg | cat | 800 | 600 |

Pandas provides two important data structures:

- **Series:** one labeled column.
- **DataFrame:** a two-dimensional table with rows and columns.

### 13.1 Create a DataFrame

~~~python
import pandas as pd

data = {
    "image": ["cat_01.jpg", "dog_01.jpg", "cat_02.jpg"],
    "label": ["cat", "dog", "cat"],
    "width": [640, 1280, 800],
    "height": [480, 720, 600]
}

df = pd.DataFrame(data)

print(df)
~~~

Output:

~~~text
        image label  width  height
0  cat_01.jpg   cat    640     480
1  dog_01.jpg   dog   1280     720
2  cat_02.jpg   cat    800     600
~~~

### 13.2 Read a CSV file

CSV stands for comma-separated values. It is a common format for storing tabular data.

~~~python
import pandas as pd

df = pd.read_csv("dataset.csv")

print(df.head())
~~~

What does \`read_csv\` do?
- Opens the CSV file.
- Reads the rows and columns.
- Infers column types where possible.
- Returns a DataFrame.

The file path must exist and the file must be readable.

Useful alternatives:

~~~python
df = pd.read_csv("dataset.csv", nrows=100)
df = pd.read_csv("dataset.csv", encoding="utf-8")
~~~

The first reads at most 100 rows. The second specifies the text encoding.

### 13.3 Inspect a DataFrame

~~~python
print(df.head())
print(df.tail())
print(df.shape)
print(df.columns)
print(df.dtypes)
print(df.info())
print(df.describe())
~~~

Understand each function:

| Function | What it tells you |
|---|---|
| \`head()\` | First five rows by default |
| \`tail()\` | Last five rows by default |
| \`shape\` | Number of rows and columns |
| \`columns\` | Column names |
| \`dtypes\` | Data type of each column |
| \`info()\` | Compact summary, types and non-null counts |
| \`describe()\` | Summary statistics for selected columns |

For example, if:

    df.shape = (1000, 4)

It means the table contains 1000 rows and 4 columns.

### 13.4 Select columns and rows

~~~python
print(df["label"])
print(df[["image", "label"]])
print(df.iloc[0])
print(df.loc[0])
~~~

Difference:

- \`df["label"]\`: select one column as a Series.
- \`df[["image", "label"]]\`: select multiple columns as a DataFrame.
- \`iloc\`: select by integer position.
- \`loc\`: select by index label.

### 13.5 Filter rows

Suppose we want only images labeled cat.

~~~python
cats = df[df["label"] == "cat"]
print(cats)
~~~

We can combine conditions:

~~~python
large_images = df[
    (df["width"] >= 800) &
    (df["height"] >= 600)
]
~~~

Use:
- \`&\` for element-wise AND.
- \`|\` for element-wise OR.
- Parentheses around each condition.

Do not use Python's \`and\` or \`or\` for these Series conditions.

### 13.6 Add or modify columns

~~~python
df["area"] = df["width"] * df["height"]
print(df[["image", "area"]])
~~~

This creates a new column named \`area\`.

Area calculation:

    area_in_pixels = width * height

For an image with width 640 and height 480:

    area = 640 * 480
         = 307200 pixels

### 13.7 Missing values

Real-world datasets often contain missing information.

Example:

~~~python
data = {
    "image": ["a.jpg", "b.jpg", "c.jpg"],
    "label": ["cat", None, "dog"],
    "width": [640, 800, None]
}

df = pd.DataFrame(data)

print(df.isna())
print(df.isna().sum())
~~~

Output of the count:

~~~text
image    0
label    1
width    1
dtype: int64
~~~

Important functions:

- \`isna()\`: identifies missing values.
- \`notna()\`: identifies present values.
- \`dropna()\`: removes rows or columns containing missing values.
- \`fillna(value)\`: replaces missing values.

Example:

~~~python
df["width"] = df["width"].fillna(df["width"].median())
~~~

This replaces missing width values with the median width.

**Do not fill every missing value with zero automatically.** A missing label is not the same as a label of zero. First investigate why the value is missing and whether replacing it is meaningful.

For a machine-learning workflow, calculate imputation values using the training data only, then apply those same values to validation and test data. This avoids data leakage.

### 13.8 Remove duplicate records

~~~python
print(df.duplicated())
df = df.drop_duplicates()
~~~

- \`duplicated()\` identifies duplicate rows.
- \`drop_duplicates()\` returns a DataFrame with duplicates removed by default.

Before removing duplicates from an image dataset, decide what makes two records duplicates. Two rows may refer to the same image under different paths, or may represent intentionally repeated observations.

### 13.9 Group and count values

~~~python
data = {
    "label": ["cat", "dog", "cat", "bird", "dog", "cat"],
    "width": [640, 800, 720, 500, 900, 600]
}

df = pd.DataFrame(data)

print(df["label"].value_counts())
print(df.groupby("label")["width"].mean())
~~~

The first counts records per label.

The second groups rows by label and calculates the average width for each label.

This is useful for checking whether a dataset is imbalanced.

### 13.10 Sort and rename

~~~python
df = df.sort_values("width", ascending=False)
df = df.rename(columns={"width": "image_width"})
~~~

- \`sort_values\`: sorts rows using one or more columns.
- \`rename\`: changes column names or index labels.

## 14. Data cleaning and normalization

Before training, features may have very different numeric scales.

Example:

| Feature | Typical range |
|---|---:|
| Age | 18 to 70 |
| Annual income | 20,000 to 2,000,000 |
| Rating | 1 to 5 |

A feature with large numbers can dominate some algorithms and optimization processes.

Two common scaling methods are min-max scaling and standardization.

### 14.1 Min-max scaling

Plain-text formula:

    scaled_value = (value - minimum) / (maximum - minimum)

This usually maps the minimum to 0 and the maximum to 1.

Example:

    minimum = 10
    maximum = 50
    value = 30

    scaled = (30 - 10) / (50 - 10)
           = 20 / 40
           = 0.5

Python:

~~~python
values = np.array([10, 20, 30, 40, 50])

minimum = values.min()
maximum = values.max()

scaled = (values - minimum) / (maximum - minimum)

print(scaled)
~~~

Output:

~~~text
[0.   0.25 0.5  0.75 1.  ]
~~~

If maximum equals minimum, the denominator is zero. Handle constant columns separately.

### 14.2 Standardization

Plain-text formula:

    standardized_value = (value - mean) / standard_deviation

This transforms values to have approximately:
- Mean = 0
- Standard deviation = 1

Example:

    value = 70
    mean = 50
    standard_deviation = 10

    standardized = (70 - 50) / 10
                 = 2

The value is two standard deviations above the mean.

Python:

~~~python
values = np.array([10.0, 20.0, 30.0, 40.0, 50.0])

mean = values.mean()
std = values.std()

standardized = (values - mean) / std

print(standardized)
print("Mean:", standardized.mean())
print("Std:", standardized.std())
~~~

Output is approximately:

~~~text
[-1.4142 -0.7071 0. 0.7071 1.4142]
Mean: 0.0
Std: 1.0
~~~

Again, calculate the mean and standard deviation from the training split only. Reuse those training statistics to transform validation and test data.

### 14.3 When should you scale image pixels?

A common image conversion is:

    float_pixel = uint8_pixel / 255.0

But this is not identical to standardization. Image models may expect a specific normalization formula, such as:

    normalized_channel = (channel - channel_mean) / channel_std

The expected mean and standard deviation are model-specific. Never assume every model uses the same values.

## 15. What is Matplotlib?

Matplotlib is a Python library for creating charts and visualizations.

It helps answer questions such as:
- Are image sizes distributed evenly?
- Is one class much more common than another?
- Are there unusually large or small values?
- Is training loss decreasing?
- Does the predicted mask look correct?

Import the plotting module:

~~~python
import matplotlib.pyplot as plt
~~~

### 15.1 Line chart

A line chart is useful for showing a trend, such as loss over training epochs.

~~~python
epochs = [1, 2, 3, 4, 5]
loss = [1.0, 0.8, 0.6, 0.45, 0.3]

plt.plot(epochs, loss, marker="o")
plt.xlabel("Epoch")
plt.ylabel("Training loss")
plt.title("Loss over time")
plt.grid(True)
plt.show()
~~~

If the loss decreases over epochs, the model is improving on that training objective. However, training loss alone does not prove good generalization.

### 15.2 Bar chart

A bar chart compares categories.

~~~python
labels = ["cat", "dog", "bird"]
counts = [100, 60, 20]

plt.bar(labels, counts)
plt.xlabel("Class")
plt.ylabel("Number of images")
plt.title("Dataset class distribution")
plt.show()
~~~

This is a quick way to spot class imbalance.

### 15.3 Histogram

A histogram shows the distribution of numeric values.

~~~python
widths = [320, 640, 640, 800, 1024, 1280, 1280, 1920]

plt.hist(widths, bins=5)
plt.xlabel("Image width")
plt.ylabel("Frequency")
plt.title("Distribution of image widths")
plt.show()
~~~

A histogram groups values into intervals called bins.

### 15.4 Scatter plot

A scatter plot shows the relationship between two numeric variables.

~~~python
widths = [320, 640, 800, 1280, 1920]
heights = [240, 480, 600, 720, 1080]

plt.scatter(widths, heights)
plt.xlabel("Image width")
plt.ylabel("Image height")
plt.title("Image dimensions")
plt.show()
~~~

This may reveal clusters, relationships or unusual samples.

### 15.5 Display an image

~~~python
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

image = mpimg.imread("sample.jpg")

plt.imshow(image)
plt.title("Input image")
plt.axis("off")
plt.show()
~~~

For an RGB image, Matplotlib generally expects channel-last image data (height, width, channels). If your image is CHW, transpose it before display.

## 16. Reproducibility: random numbers and seeds

Machine-learning programs often use random operations:
- Splitting data.
- Initializing model parameters.
- Shuffling training examples.
- Selecting random augmentations.

A random seed helps make a random sequence repeatable.

~~~python
import numpy as np

np.random.seed(42)

print(np.random.rand(3))
print(np.random.randint(0, 10, size=5))
~~~

If you run the same code again with the same NumPy version and execution sequence, the generated values are repeatable.

For PyTorch, a common starting point is:

~~~python
import torch

torch.manual_seed(42)
~~~

A seed alone does not guarantee complete reproducibility across all hardware, libraries, parallel operations or GPU kernels. It is a useful first step, not an absolute guarantee.

## 17. Complete practical lab — audit an image dataset

We will create a small dataset table, inspect it, find missing values, count classes, calculate image areas and plot the class distribution.

~~~python
import pandas as pd
import matplotlib.pyplot as plt

records = [
    {"image": "a.jpg", "label": "cat", "width": 640, "height": 480},
    {"image": "b.jpg", "label": "dog", "width": 1280, "height": 720},
    {"image": "c.jpg", "label": "cat", "width": 800, "height": 600},
    {"image": "d.jpg", "label": "bird", "width": 500, "height": 500},
    {"image": "e.jpg", "label": "dog", "width": 1024, "height": 768},
]

df = pd.DataFrame(records)

# 1. Inspect table size and column types.
print("Shape:", df.shape)
print(df.dtypes)

# 2. Check missing values.
print("Missing values:")
print(df.isna().sum())

# 3. Count examples per class.
counts = df["label"].value_counts()
print("Class counts:")
print(counts)

# 4. Calculate the number of pixels per image.
df["area"] = df["width"] * df["height"]
print(df[["image", "area"]])

# 5. Plot class distribution.
counts.plot(kind="bar")
plt.xlabel("Class")
plt.ylabel("Image count")
plt.title("Training dataset class balance")
plt.tight_layout()
plt.show()
~~~

Expected key results:

~~~text
Shape: (5, 4)

Class counts:
cat     2
dog     2
bird    1
~~~

The area for the first image is:

    640 * 480 = 307200 pixels

What this lab teaches:
1. A DataFrame stores metadata about images.
2. Missing-value checks reveal incomplete records.
3. Class counts help detect dataset imbalance.
4. Derived columns can summarize image properties.
5. Charts help us understand the dataset before training.

## 18. Build a reusable dataset-inspection function

A good program should not repeat the same inspection code everywhere.

~~~python
import pandas as pd

def inspect_dataset(frame):
    required_columns = {"image", "label"}

    missing_columns = required_columns - set(frame.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    print("Rows and columns:", frame.shape)
    print("\nColumn types:")
    print(frame.dtypes)

    print("\nMissing values:")
    print(frame.isna().sum())

    print("\nLabel counts:")
    print(frame["label"].value_counts(dropna=False))

    print("\nDuplicate rows:")
    print(frame.duplicated().sum())
~~~

Function explanation:

- \`required_columns\`: the columns that must exist.
- \`set(frame.columns)\`: turns the available column names into a set.
- Set subtraction finds required names that are absent.
- \`raise ValueError(...)\`: stops with a clear error if the input table is invalid.
- \`value_counts(dropna=False)\`: includes missing labels in the counts.
- \`duplicated().sum()\`: counts duplicate rows.

Try passing a DataFrame without a label column. The function should raise a useful error instead of producing misleading results.

## 19. Common mistakes and debugging

1. **Confusing a Python list with a NumPy array:** lists do not support NumPy-style element-wise arithmetic by default.
2. **Using \`*\` for matrix multiplication:** in NumPy, \`*\` is element-wise multiplication; use \`@\` or \`np.matmul\` for matrix multiplication.
3. **Misreading axis:** \`axis=0\` produces per-column results; \`axis=1\` produces per-row results.
4. **Reshaping to an impossible shape:** the total number of elements must remain unchanged.
5. **Mixing HWC and CHW:** check channel order before passing an image to a model.
6. **Using the wrong dtype:** image bytes may be \`uint8\`, while model input often expects \`float32\`.
7. **Dividing by 255 without checking the input range:** do not normalize data twice.
8. **Filling every missing value with zero:** this can create false information.
9. **Scaling before splitting data:** compute scaling statistics from training data only.
10. **Using \`and\` instead of \`&\` for Pandas filters:** use parentheses and element-wise operators.
11. **Assuming \`loc\` and \`iloc\` mean the same thing:** one uses labels; the other uses integer positions.
12. **Plotting CHW images directly:** transpose to HWC for normal RGB display.
13. **Ignoring class imbalance:** a model can appear accurate by favoring a common class.
14. **Assuming a seed guarantees perfect reproducibility:** hardware and library operations can still affect results.
15. **Not checking file paths:** \`read_csv\` and image loaders fail if the path is wrong or inaccessible.

## 20. Assignments with complete solutions

### Assignment 1 — create and inspect an array

Create an array containing 5, 10, 15, 20 and 25. Print its shape, dimension count and mean.

Solution:

~~~python
import numpy as np

values = np.array([5, 10, 15, 20, 25])

print(values.shape)
print(values.ndim)
print(values.mean())
~~~

Output:

~~~text
(5,)
1
15.0
~~~

### Assignment 2 — calculate row and column means

Given:

    X = [[1, 2],
         [3, 4],
         [5, 6]]

Find the column-wise and row-wise means.

Solution:

~~~python
import numpy as np

X = np.array([
    [1, 2],
    [3, 4],
    [5, 6]
])

print(X.mean(axis=0))
print(X.mean(axis=1))
~~~

Output:

~~~text
[3. 4.]
[1.5 3.5 5.5]
~~~

### Assignment 3 — use vectorization

Add 5 to each value in [10, 20, 30, 40].

Solution:

~~~python
import numpy as np

values = np.array([10, 20, 30, 40])
print(values + 5)
~~~

Output:

~~~text
[15 25 35 45]
~~~

### Assignment 4 — normalize values using min-max scaling

Given [10, 20, 30, 40, 50], scale the values to [0, 1].

Solution:

~~~python
import numpy as np

values = np.array([10, 20, 30, 40, 50], dtype=np.float32)

minimum = values.min()
maximum = values.max()

if maximum == minimum:
    scaled = np.zeros_like(values)
else:
    scaled = (values - minimum) / (maximum - minimum)

print(scaled)
~~~

Output:

~~~text
[0.   0.25 0.5  0.75 1.  ]
~~~

### Assignment 5 — create a Pandas DataFrame

Create a table with image names, labels and widths. Print only rows where the label is dog.

Solution:

~~~python
import pandas as pd

df = pd.DataFrame({
    "image": ["a.jpg", "b.jpg", "c.jpg"],
    "label": ["cat", "dog", "dog"],
    "width": [640, 800, 1024]
})

print(df[df["label"] == "dog"])
~~~

Expected rows:

~~~text
  image label  width
1 b.jpg   dog    800
2 c.jpg   dog   1024
~~~

### Assignment 6 — find missing values

~~~python
import pandas as pd

df = pd.DataFrame({
    "image": ["a.jpg", "b.jpg", "c.jpg"],
    "label": ["cat", None, "dog"],
    "width": [640, 800, None]
})

print(df.isna().sum())
~~~

Output:

~~~text
image    0
label    1
width    1
dtype: int64
~~~

### Assignment 7 — group and count labels

~~~python
import pandas as pd

df = pd.DataFrame({
    "label": ["cat", "dog", "cat", "bird", "dog", "cat"]
})

print(df["label"].value_counts())
~~~

Output:

~~~text
cat     3
dog     2
bird    1
~~~

### Assignment 8 — calculate image area

~~~python
import pandas as pd

df = pd.DataFrame({
    "image": ["a.jpg", "b.jpg"],
    "width": [640, 1280],
    "height": [480, 720]
})

df["area"] = df["width"] * df["height"]
print(df["area"].tolist())
~~~

Output:

~~~text
[307200, 921600]
~~~

### Assignment 9 — understand image layout

An image has shape:

    (480, 640, 3)

What is the layout and what will the shape become after converting to CHW?

Solution:

- 480 = height.
- 640 = width.
- 3 = RGB channels.
- Original layout = HWC.
- CHW shape = (3, 480, 640).

Code:

~~~python
import numpy as np

image = np.zeros((480, 640, 3), dtype=np.uint8)
chw = np.transpose(image, (2, 0, 1))

print(chw.shape)
~~~

Output:

~~~text
(3, 480, 640)
~~~

### Assignment 10 — create a histogram

~~~python
import matplotlib.pyplot as plt

widths = [320, 640, 640, 800, 1024, 1280, 1280, 1920]

plt.hist(widths, bins=5)
plt.xlabel("Image width")
plt.ylabel("Count")
plt.title("Image width distribution")
plt.show()
~~~

The chart should show how often different image widths occur.

## 21. Interview questions and answers

**Q1. What is NumPy?**  
A Python library for fast numerical computing with multidimensional arrays.

**Q2. What is an ndarray?**  
NumPy's main array type. It stores elements in a structured, typed multidimensional container.

**Q3. What is vectorization?**  
Applying operations to whole arrays rather than writing an explicit Python loop for every element.

**Q4. What does shape represent?**  
The size of an array along each dimension.

**Q5. What is the difference between shape and ndim?**  
Shape gives the size of every dimension; ndim gives the number of dimensions.

**Q6. What does axis=0 mean?**  
Reduce or collapse the row dimension, producing a result for each column in a 2-D array.

**Q7. What does axis=1 mean?**  
Reduce or collapse the column dimension, producing a result for each row in a 2-D array.

**Q8. What is broadcasting?**  
A NumPy mechanism that allows operations between arrays with compatible shapes.

**Q9. What is the difference between reshape and transpose?**  
Reshape changes dimensions while preserving element order; transpose reorders axes.

**Q10. What is Pandas?**  
A Python library for working with labeled tabular data.

**Q11. What is a DataFrame?**  
A two-dimensional labeled table with rows and columns.

**Q12. What is a Series?**  
A one-dimensional labeled array, often representing one DataFrame column.

**Q13. How do you find missing values?**  
Use \`df.isna()\` and summarize with \`df.isna().sum()\`.

**Q14. What is the difference between loc and iloc?**  
\`loc\` selects using labels; \`iloc\` selects using integer positions.

**Q15. What does groupby do?**  
It groups records by one or more keys so that calculations can be performed for each group.

**Q16. What is Matplotlib used for?**  
Creating charts and visualizations such as line plots, bar charts, histograms and scatter plots.

**Q17. What is the difference between a histogram and a bar chart?**  
A histogram shows the distribution of numeric values grouped into bins; a bar chart compares categories.

**Q18. What is normalization?**  
Transforming numeric values to a chosen scale or distribution using a defined formula.

**Q19. Why should scaling statistics be computed on training data only?**  
To avoid leaking information from validation or test data into training.

**Q20. Why convert image data from uint8 to float32?**  
Many model operations expect floating-point inputs, often with values scaled or normalized according to the model's requirements.

## 22. How Day 6 connects to your segmentation work

Consider a dataset containing thousands of images and segmentation masks.

### Step 1 — Pandas manages metadata

A CSV can store:

    image_path, mask_path, width, height, split

Pandas can check:
- Missing image paths.
- Missing mask paths.
- Duplicate records.
- Image dimensions.
- Number of examples in each split.

### Step 2 — NumPy prepares numerical data

An image loader may return an array:

    image.shape = (height, width, 3)
    image.dtype = uint8

Convert to float:

    image = image.astype(float32)

Scale pixel range:

    image = image / 255.0

Reorder channels if required:

    HWC -> CHW

Add a batch dimension when required:

    CHW -> BCHW

The model's documented input contract determines the exact required shape, dtype, channel order and normalization.

### Step 3 — Matplotlib checks the data visually

Before training, display:
- The original image.
- Its ground-truth mask.
- The image with mask overlay.
- The predicted mask after inference.

A shape or color-channel error can be much easier to spot visually than by reading code.

### Step 4 — NumPy and Pandas support evaluation

You can inspect:
- Number of pixels in each class.
- Empty masks.
- Image dimensions.
- Class imbalance.
- Prediction distributions.
- Per-image evaluation metrics.

These checks reduce the chance of training a model on broken or incorrectly labeled data.

## 23. Day 6 quick revision sheet

| Topic | Remember |
|---|---|
| Python variable | A name referring to a value |
| Function | Reusable block of code |
| NumPy ndarray | Typed multidimensional array |
| shape | Size of each dimension |
| ndim | Number of dimensions |
| Vectorization | Operate on whole arrays |
| mean | sum_of_values / count |
| axis=0 | Per-column result for a 2-D array |
| axis=1 | Per-row result for a 2-D array |
| Broadcasting | Operations on compatible shapes |
| DataFrame | Labeled 2-D table |
| Series | Labeled 1-D data |
| isna().sum() | Count missing values per column |
| groupby | Group rows for calculations |
| Histogram | Distribution of numeric values |
| HWC | Height, Width, Channels |
| CHW | Channels, Height, Width |
| uint8 | Integer pixel values commonly in [0, 255] |
| float32 | 32-bit floating-point values |
| Min-max scaling | (value - min) / (max - min) |
| Standardization | (value - mean) / standard_deviation |

## 24. Day 6 completion checklist

- [ ] I can create Python variables, lists and dictionaries.
- [ ] I can write a function with parameters and a return value.
- [ ] I can create a NumPy array and inspect shape, ndim and dtype.
- [ ] I understand indexing, slicing and reshape.
- [ ] I can explain vectorization.
- [ ] I understand axis=0 and axis=1.
- [ ] I can explain broadcasting with a small example.
- [ ] I can represent an RGB image using NumPy.
- [ ] I understand uint8, float32 and basic image normalization.
- [ ] I can read and inspect a CSV using Pandas.
- [ ] I can find missing values, filter rows and group records.
- [ ] I can create a line chart, bar chart and histogram.
- [ ] I understand why preprocessing statistics must be learned from training data only.
- [ ] I can build a small image-dataset audit program.

**Completion rule:** Try to complete the assignments without looking at the solutions first. Aim to explain each function in your own words, not just reproduce the code.

**Next lesson:** Day 7 — begin the Machine Learning fundamentals section of the roadmap.
