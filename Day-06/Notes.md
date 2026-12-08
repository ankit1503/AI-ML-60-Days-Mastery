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
