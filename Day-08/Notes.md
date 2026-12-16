# Day 08 — Datasets, Features, Labels, and Data Splits

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
A dataset contains samples. Features are model inputs and labels are targets. Training data fits parameters; validation data guides model and hyperparameter choices; test data estimates final generalization. Data leakage occurs when information unavailable at prediction time enters training or evaluation.

## 2. Worked example / key equation
A common split is 70/15/15 or 80/10/10, but choose based on dataset size, grouping, and deployment distribution. Split before fitting preprocessing statistics.

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
from sklearn.model_selection import train_test_split
X = list(range(100))
y = [v % 2 for v in X]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(len(X_train), len(X_test))
```

## 4. Practical exercises
1. Create train/validation/test splits
2. use stratification for imbalanced classes
3. describe a leakage scenario involving duplicate images or patient IDs.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is a sample?**
One example in a dataset.

**Q2. What is a feature?**
An input variable or representation.

**Q3. What is a label?**
The target value to predict.

**Q4. Why separate validation and test sets?**
Validation guides choices; test is reserved for final evaluation.

**Q5. What is data leakage?**
Unintended use of information that would not be available at prediction time.

**Q6. What is stratified splitting?**
Preserving class proportions across splits.

**Q7. When use group splitting?**
When related samples must not cross splits, such as frames from one video.

**Q8. Should normalization be fit before splitting?**
No; fit preprocessing on training data only.

**Q9. What is distribution shift?**
Difference between training and deployment data distributions.

**Q10. Why keep a test set untouched?**
To reduce optimistic bias in final performance estimates.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 09 in the roadmap.


---

# Day 8 — Complete classroom lesson: Datasets, Features, Labels and Data Splits

> **GitHub formula compatibility:** All equations are written in plain text and explained with examples. You do not need LaTeX support to read this lesson.

## 8. Why data matters more than you think

A machine-learning model learns from data. If the data is incorrect, incomplete, duplicated, biased or prepared incorrectly, the model can learn the wrong patterns.

Imagine you are building an image-segmentation model. You have 20,000 images and corresponding masks.

Before training, you need to answer:
- What does one sample mean?
- Which parts are model inputs?
- What is the correct target?
- Are the labels accurate?
- Are images and masks paired correctly?
- Are duplicate or related images split across training and test sets?
- Does the test set represent the real-world images?
- Did preprocessing accidentally use information from the test set?

These questions are part of machine-learning engineering, not optional housekeeping.

## 9. What is a dataset?

A dataset is a collection of examples used to train, validate or evaluate a machine-learning system.

A dataset may be:
- A table of customer records.
- A collection of images and labels.
- Audio recordings with transcripts.
- Text documents with categories.
- Videos with frame-level annotations.
- Sensor readings over time.

Each individual example is called a **sample**, **observation** or **data point**.

Example image dataset:

| Sample ID | Image path | Width | Height | Label |
|---|---|---:|---:|---|
| 1 | cat_001.jpg | 640 | 480 | cat |
| 2 | dog_001.jpg | 800 | 600 | dog |
| 3 | bird_001.jpg | 1280 | 720 | bird |

![Dataset anatomy](images/dataset-anatomy.svg)

In this table:
- Each row is one sample.
- Image path identifies the input file.
- Width and height are input features if the model uses them.
- Label is the target we want the model to predict.

For a real image classifier, the pixel values are also part of the input, even though the table stores only the image path.

## 10. What are features?

A feature is a piece of information given to a model as input.

Examples:
- House prediction: area, location, number of rooms.
- Spam detection: word counts, sender information, message representation.
- Image classification: pixel values or learned image embeddings.
- Segmentation: image pixels, prompt information and possibly other model inputs.

A dataset often represents its features as a matrix X.

    X = input feature matrix

For N samples and D features:

    shape of X = (N, D)

Where:
- N = number of samples.
- D = number of features for each sample.

Example:

| Sample | Age | Annual income |
|---|---:|---:|
| A | 25 | 500000 |
| B | 30 | 800000 |
| C | 40 | 1200000 |

Then:

    X = [
        [25, 500000],
        [30, 800000],
        [40, 1200000]
    ]

    shape(X) = (3, 2)

There are 3 samples and 2 features per sample.

### 10.1 Feature types

**Numerical features**

Values that represent quantities.

Examples:
- Age = 30.
- Height = 175.5 cm.
- Price = 500000.
- Number of visits = 12.

Numerical features may be:
- Continuous: can take many values within a range, such as height.
- Discrete: countable values, such as number of purchases.

**Categorical features**

Values that represent groups or categories.

Examples:
- City = Bangalore.
- Color = red.
- Device type = mobile.
- Payment mode = UPI.

Categorical values are not automatically meaningful as numbers. For example:

    red = 1
    blue = 2
    green = 3

These numbers do not mean green is greater than red. A model needs an appropriate encoding, such as one-hot encoding or a learned embedding.

**Ordinal features**

Categories with a meaningful order.

Example:

    small < medium < large

The ordering matters, but the distance between categories may not be equal.

**Text and image features**

Text may be represented using token IDs or embeddings. Images may be represented as pixel arrays or feature vectors produced by an encoder.

## 11. What is a label or target?

A label is the correct output associated with a training example. It is also called the target.

Examples:

| Task | Input | Label / target |
|---|---|---|
| Spam classification | Email content | spam / not spam |
| House-price prediction | House features | Sale price |
| Image classification | Image | cat / dog / bird |
| Image segmentation | Image | Pixel-level mask |
| Sentiment analysis | Review text | Positive / negative |

We often use:
- X for model inputs.
- y for target labels.

The learning problem can be written as:

    predicted_y = model(X)

Training tries to make:

    predicted_y approximately equal to y

The model is not given the correct target when it makes a normal prediction. The target is used during training to calculate the loss.

### 11.1 Classification labels

For a binary classification problem:

    y = 0 means not spam
    y = 1 means spam

For multi-class classification, labels may be:

    0 = cat
    1 = dog
    2 = bird

The numbers are class identifiers, not quantities. Class 2 is not “twice” class 1.

### 11.2 Regression targets

For house-price prediction, the target could be:

    y = 7500000

The target is a continuous numeric quantity.

### 11.3 Segmentation masks as labels

In image segmentation, the label is not one value for the entire image. It can be a mask with a label for each pixel.

For a binary mask:

    0 = background
    1 = foreground object

For an image of shape:

    image shape = (H, W, 3)

A simple binary mask may have:

    mask shape = (H, W)

Each mask position indicates whether the corresponding image pixel belongs to the target object.

For multi-class segmentation:

    mask[y, x] = class_id

A mask may have more than two possible class IDs.

**Important:** A segmentation mask must be aligned with its source image. If the image is resized, cropped, flipped or rotated, the mask must receive the corresponding geometric transformation. For class-ID masks, use nearest-neighbor interpolation so new pixels do not get invalid blended class values.

## 12. Understand the complete X and y relationship

Suppose we want to predict whether a customer will leave a service.

| Age | Monthly fee | Support calls | Churn |
|---:|---:|---:|---:|
| 25 | 500 | 1 | 0 |
| 45 | 900 | 5 | 1 |
| 32 | 700 | 0 | 0 |

Features:

    X = [
        [25, 500, 1],
        [45, 900, 5],
        [32, 700, 0]
    ]

Labels:

    y = [0, 1, 0]

Shapes:

    X.shape = (3, 3)
    y.shape = (3,)

This means:
- Three customer samples.
- Three input features per sample.
- One target label per sample.

The number of rows in X and y must correspond to the same examples in the same order.

If you shuffle X without shuffling y in exactly the same way, you break the input-target pairing and corrupt the training data.

## 13. Why do we split a dataset?

If we train and evaluate on exactly the same examples, we cannot reliably tell whether the model learned a pattern that works on new data.

A model may memorize training examples instead of learning patterns that generalize.

To estimate how it performs on unseen data, we divide the dataset into separate parts.

The three common splits are:

1. Training set.
2. Validation set.
3. Test set.

![Train validation test split](images/data-splitting.svg)

### 13.1 Training set

Used to fit the model parameters.

For example:
- The model sees training images.
- It predicts masks.
- The loss compares predicted masks with ground-truth masks.
- Backpropagation updates model weights.

The training set is where the model learns.

### 13.2 Validation set

Used during model development to make choices such as:
- Which model architecture to use.
- Which learning rate works better.
- How many epochs to train.
- Which checkpoint to keep.
- Which preprocessing or augmentation strategy works best.

The validation set is not normally used to directly update model weights through the training loss.

Repeatedly tuning against the validation set can overfit the development process to that validation data. Keep a separate test set for final evaluation.

### 13.3 Test set

Used for final evaluation after model choices have been made.

It estimates how well the chosen model performs on data it has not used for training or validation-based tuning.

Do not repeatedly adjust the model based on test results. If you do, the test set gradually becomes another validation set.

## 14. Common split ratios

Some common choices:

| Training | Validation | Test | Example use |
|---:|---:|---:|---|
| 70% | 15% | 15% | General starting point |
| 80% | 10% | 10% | Common when data is sufficient |
| 90% | 5% | 5% | Larger training allocation |

There is no universally correct split ratio.

Consider:
- Total number of samples.
- Number of classes.
- Rare classes.
- Whether samples are related in groups.
- Time ordering.
- Expected deployment distribution.

For a very small dataset, a fixed validation/test split may be unstable. Cross-validation can be useful for some problems, but it must respect groups and time ordering when those matter.

### 14.1 Numerical split example

Suppose:

    total_samples = 10000

Use an 80/10/10 split.

    training_samples = 10000 * 0.80 = 8000
    validation_samples = 10000 * 0.10 = 1000
    test_samples = 10000 * 0.10 = 1000

Check:

    8000 + 1000 + 1000 = 10000

All examples should be assigned according to the chosen splitting strategy, without accidental overlap.

## 15. Random splitting

A random split shuffles examples and assigns them to different subsets.

~~~python
from sklearn.model_selection import train_test_split

X = list(range(100))
y = [value % 2 for value in X]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(len(X_train))
print(len(X_test))
~~~

Output:

~~~text
80
20
~~~

Understand the arguments:

- X: input samples.
- y: corresponding labels.
- test_size=0.2: allocate 20% to the test subset.
- random_state=42: makes the shuffle repeatable.
- The function returns X_train, X_test, y_train and y_test.

For a three-way split, first separate the test set, then split the remaining data into training and validation.

~~~python
from sklearn.model_selection import train_test_split

X = list(range(100))
y = [value % 2 for value in X]

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y
)

# 10% of the remaining 90% = 9% of the full dataset.
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=1/9,
    random_state=42,
    stratify=y_train_val
)

print(len(X_train), len(X_val), len(X_test))
~~~

Expected sizes:

~~~text
80 10 10
~~~

## 16. Stratified splitting — preserve class proportions

Random splitting can accidentally place too few examples of a rare class in a subset.

Suppose a dataset contains:

    900 examples of class 0
    100 examples of class 1

Total:

    1000 examples

Class proportions:

    class_0 proportion = 900 / 1000 = 90%
    class_1 proportion = 100 / 1000 = 10%

A stratified split tries to preserve these class proportions in each subset.

For a 20% test set, we expect approximately:

    class_0 test examples = 200 * 0.90 = 180
    class_1 test examples = 200 * 0.10 = 20

Use scikit-learn:

~~~python
from sklearn.model_selection import train_test_split

X = list(range(1000))
y = [0] * 900 + [1] * 100

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train class 1:", sum(y_train), "of", len(y_train))
print("Test class 1:", sum(y_test), "of", len(y_test))
~~~

Expected counts:

~~~text
Train class 1: 80 of 800
Test class 1: 20 of 200
~~~

The proportions are preserved.

**Important:** Stratification is mainly used when samples have class labels. It does not solve every sampling problem. For segmentation, the class distribution may exist at the pixel level, and preserving image-level categories alone may not preserve rare-pixel coverage.

## 17. Group-based splitting — keep related samples together

This is extremely important for image, video, medical and user datasets.

Imagine you have 100 videos. Each video has 100 frames.

If you randomly split individual frames:
- Frame 1 of Video A may go to training.
- Frame 2 of Video A may go to testing.

The frames may be almost identical. The model can appear to perform well because it has already seen very similar content during training.

This is a form of data leakage.

![Related frames crossing the split](images/data-leakage.svg)

The solution is group-based splitting.

Keep all frames from the same video in one subset.

Other examples:
- Keep all images of one patient in one split.
- Keep all records from one customer in one split.
- Keep all photos from one capture session together when they are highly related.
- Keep all crops from one original image in one split.

### 17.1 GroupShuffleSplit example

~~~python
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

X = np.arange(12).reshape(-1, 1)

# Four source videos, each contributing three frames.
groups = [
    "video_A", "video_A", "video_A",
    "video_B", "video_B", "video_B",
    "video_C", "video_C", "video_C",
    "video_D", "video_D", "video_D"
]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, groups=groups)
)

train_groups = set(np.array(groups)[train_idx])
test_groups = set(np.array(groups)[test_idx])

print("Train groups:", train_groups)
print("Test groups:", test_groups)
print("Overlap:", train_groups.intersection(test_groups))
~~~

The overlap should be an empty set.

GroupShuffleSplit chooses groups, not individual rows. The exact number of rows in the test set can vary because groups may have different sizes.

If you need class proportions and group isolation together, look into stratified group splitting and verify that your dataset has enough groups for the desired split.

## 18. Time-based splitting

For time-dependent problems, random splitting can be incorrect.

Example: predicting tomorrow's electricity demand.

If you randomly split dates:
- Some later dates may be used for training.
- Earlier dates may be used for testing.

That can create an unrealistic evaluation because the model is effectively learning from the future.

Instead:

    earlier dates  -> training
    later dates    -> validation
    latest dates   -> testing

Example:

| Period | Split |
|---|---|
| January–June | Training |
| July | Validation |
| August | Test |

The correct dates depend on the problem and how far into the future the model must predict.

For time series, do not shuffle examples unless the problem and evaluation design explicitly allow it.

## 19. What is data leakage?

Data leakage occurs when information that would not legitimately be available to the model at prediction time influences training or evaluation.

It can make test performance look much better than real-world performance.

### 19.1 Duplicate leakage

The same image or a near-identical copy appears in both training and test sets.

The model may recognize the image rather than generalize to new images.

### 19.2 Group leakage

Frames from the same video, or images from the same patient, appear in different subsets.

The model can exploit shared subject-specific patterns.

### 19.3 Preprocessing leakage

Incorrect workflow:

1. Combine training and test data.
2. Calculate mean and standard deviation.
3. Normalize all data.
4. Split into training and test.

The preprocessing has used information from the test set.

Correct workflow:

1. Split the data.
2. Fit preprocessing statistics using training data only.
3. Apply the fitted transformation to training, validation and test data.

For standardization:

    training_mean = mean(training_feature_values)
    training_std = std(training_feature_values)

    transformed_value =
        (value - training_mean) / training_std

Use the training mean and training standard deviation for every split.

### 19.4 Target leakage

Suppose you want to predict whether a customer will cancel a subscription next month.

If one feature is:

    cancellation_date

That information directly reveals the future outcome. It would not be available at the intended prediction time.

A model using it may achieve excellent test accuracy but fail in production.

### 19.5 Leakage through feature selection

If you use the complete dataset, including test labels, to choose the most predictive features, test information has influenced model development.

Feature selection must be performed using training data, or within cross-validation folds, not by inspecting test labels.

## 20. Correct preprocessing using a Pipeline

Scikit-learn pipelines help keep preprocessing and model fitting together.

Example:

~~~python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Two numeric features and a binary target.
X = np.array([
    [20, 200],
    [22, 220],
    [25, 250],
    [30, 300],
    [35, 350],
    [40, 400],
    [45, 450],
    [50, 500],
    [55, 550],
    [60, 600]
], dtype=float)

y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression()
)

pipeline.fit(X_train, y_train)

print("Test accuracy:", pipeline.score(X_test, y_test))
~~~

Why is this safer?

- The pipeline fits StandardScaler using X_train during \`fit\`.
- The same fitted scaler transforms training data during fitting.
- During \`score\`, the test data is transformed using training-set statistics.
- The test set does not determine the scaler's mean or standard deviation.

A pipeline reduces common leakage mistakes and makes preprocessing reproducible.

## 21. Dataset quality checks before training

A dataset should be audited before model training.

Check the following:

### 21.1 Missing records

- Does every image path exist?
- Does every image have a label?
- Does every segmentation image have its corresponding mask?
- Are any required metadata columns missing?

### 21.2 Invalid values

- Negative image width or height.
- Invalid class IDs.
- Empty file paths.
- NaN or infinite numeric values.
- Corrupted image files.

### 21.3 Duplicates

- Exact duplicate files.
- Same image with different filenames.
- Near-duplicate images.
- Repeated frames from one video.

### 21.4 Label quality

- Does the label match the image?
- Are masks aligned?
- Are class IDs valid?
- Are some classes missing?
- Are annotation conventions consistent?

### 21.5 Distribution

- How many samples exist per class?
- Are image sizes varied?
- Does each split contain relevant categories?
- Does the test set resemble expected deployment data?

## 22. Build a dataset audit program

This mini-project checks a CSV file with the following expected columns:

    image_path, label, group_id

~~~python
import pandas as pd
from pathlib import Path

def audit_dataset(csv_path):
    df = pd.read_csv(csv_path)

    required = {"image_path", "label", "group_id"}
    missing_columns = required - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    print("Dataset shape:", df.shape)

    print("\\nMissing values:")
    print(df[list(required)].isna().sum())

    print("\\nLabel counts:")
    print(df["label"].value_counts(dropna=False))

    print("\\nDuplicate rows:", df.duplicated().sum())

    missing_files = []
    for path in df["image_path"].dropna():
        if not Path(path).is_file():
            missing_files.append(path)

    print("\\nMissing files:", len(missing_files))
    for path in missing_files[:10]:
        print(path)

    print("\\nUnique groups:", df["group_id"].nunique())

# Example:
# audit_dataset("dataset_metadata.csv")
~~~

What this program does:
1. Loads the CSV.
2. Checks that required columns exist.
3. Reports missing values.
4. Counts labels.
5. Counts duplicate rows.
6. Checks whether image files exist.
7. Counts unique groups.

For a large dataset, file-existence checks can take time. In production, you may batch or parallelize them and record a report rather than printing every path.

## 23. Practical segmentation dataset example

Imagine a dataset contains:

    images/
        image_001.jpg
        image_002.jpg
        image_003.jpg

    masks/
        image_001.png
        image_002.png
        image_003.png

    metadata.csv

The metadata could contain:

| image_path | mask_path | subject_id | split_group |
|---|---|---|---|
| images/image_001.jpg | masks/image_001.png | person_01 | session_A |
| images/image_002.jpg | masks/image_002.png | person_01 | session_A |
| images/image_003.jpg | masks/image_003.png | person_02 | session_B |

For a realistic evaluation:
- Keep images and masks paired.
- Keep all samples from one subject or capture session in the same split if they are correlated.
- Check mask dimensions and alignment.
- Check that class IDs are valid.
- Do not fit normalization statistics using validation or test data.
- Evaluate on subjects or sessions that the model did not see during training.

If images from the same person appear in training and test, the model may learn person-specific appearance. A subject-wise split tests generalization to new people more honestly.

## 24. Common mistakes and debugging checklist

1. **Mismatched X and y order:** inputs and labels must refer to the same samples in the same order.
2. **Treating IDs as meaningful numeric features:** an ID such as 1002 is often just an identifier.
3. **Encoding categories as arbitrary numbers:** this can create a false numeric ordering.
4. **Using a label that is unavailable at prediction time:** this causes target leakage.
5. **Training and testing on the same examples:** this gives an optimistic estimate.
6. **Tuning repeatedly against the test set:** the test set stops being an independent final evaluation.
7. **Ignoring class imbalance:** a split may contain too few examples of a rare class.
8. **Using stratification when groups must stay together:** class balance does not prevent group leakage.
9. **Randomly splitting time-series data:** future information can leak into past predictions.
10. **Fitting normalization on all data:** fit preprocessing on training data only.
11. **Splitting image frames instead of source videos:** related frames can cross the split.
12. **Separating image and mask pairs:** the training input and target no longer correspond.
13. **Resizing masks with bilinear interpolation:** this can create invalid class IDs; use nearest-neighbor for discrete label masks.
14. **Ignoring deployment distribution:** a random test set may not represent future real-world inputs.
15. **Not recording the split:** reproducibility requires saving the split assignment or the rule and seed used to create it.

## 25. Assignments with complete solutions

### Assignment 1 — identify samples, features and labels

Given this table:

| Age | Income | Churn |
|---:|---:|---:|
| 25 | 500000 | 0 |
| 40 | 900000 | 1 |
| 30 | 700000 | 0 |

Answer:
- Number of samples?
- Number of features?
- Which column is the target?

Solution:
- Samples = 3.
- Features = 2: age and income.
- Target = churn.

### Assignment 2 — write X and y

Solution:

    X = [
        [25, 500000],
        [40, 900000],
        [30, 700000]
    ]

    y = [0, 1, 0]

Shapes:

    X.shape = (3, 2)
    y.shape = (3,)

### Assignment 3 — calculate split sizes

There are 5000 samples. Use 70/15/15.

Solution:

    training = 5000 * 0.70 = 3500
    validation = 5000 * 0.15 = 750
    test = 5000 * 0.15 = 750

Check:

    3500 + 750 + 750 = 5000

### Assignment 4 — understand stratification

A dataset has 800 class-0 samples and 200 class-1 samples. A 20% test split is used.

Solution:

    total = 1000
    test size = 200

    class 0 test = 200 * 0.80 = 160
    class 1 test = 200 * 0.20 = 40

Expected test distribution:
- 160 class-0 examples.
- 40 class-1 examples.

### Assignment 5 — choose the correct split strategy

A. 10,000 unrelated customer records with binary labels.  
B. Many frames from each of 50 videos.  
C. Daily sales data used to predict future sales.  
D. Several medical images from each patient.

Solutions:

- A: Stratified random split is often suitable.
- B: Group split by video.
- C: Time-based split.
- D: Group split by patient.

The exact strategy still depends on the intended deployment scenario.

### Assignment 6 — identify leakage

A developer calculates the mean and standard deviation using both training and test data, then normalizes both.

What is wrong?

Solution:

The test data influenced preprocessing. Fit the mean and standard deviation on training data only, then reuse those values for validation and test.

### Assignment 7 — write a three-way split

~~~python
from sklearn.model_selection import train_test_split

X = list(range(100))
y = [value % 2 for value in X]

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=1/9,
    random_state=42,
    stratify=y_train_val
)

print(len(X_train), len(X_val), len(X_test))
~~~

Output:

~~~text
80 10 10
~~~

### Assignment 8 — verify no group overlap

~~~python
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

X = np.arange(20).reshape(-1, 1)
groups = ["A"] * 5 + ["B"] * 5 + ["C"] * 5 + ["D"] * 5

splitter = GroupShuffleSplit(
    n_splits=1, test_size=0.25, random_state=42
)

train_idx, test_idx = next(splitter.split(X, groups=groups))

train_groups = set(np.array(groups)[train_idx])
test_groups = set(np.array(groups)[test_idx])

assert train_groups.isdisjoint(test_groups)
print("No group leakage")
~~~

Output:

~~~text
No group leakage
~~~

### Assignment 9 — identify target leakage

You want to predict whether a customer will cancel next month. Your feature table includes the actual cancellation date.

Solution:

The cancellation date reveals the target outcome and is unavailable at prediction time. Remove it and use only information available at the intended prediction moment.

### Assignment 10 — segmentation split design

You have 5000 images from 100 patients, with 50 images per patient. How should you split the data if the goal is to evaluate on unseen patients?

Solution:

Use patient-level group splitting. All images from one patient must remain in a single subset. Do not randomly split individual images.

## 26. Interview questions and answers

**Q1. What is a dataset?**  
A collection of samples used to train, validate or evaluate a model.

**Q2. What is a sample?**  
One example or observation in the dataset.

**Q3. What is a feature?**  
An input variable or representation supplied to the model.

**Q4. What is a label?**  
The target output the model is trained to predict.

**Q5. What is the difference between X and y?**  
X contains model inputs; y contains the corresponding target values.

**Q6. Why do we split data?**  
To train the model and estimate how well it generalizes to unseen examples.

**Q7. What is the training set?**  
The data used to fit model parameters.

**Q8. What is the validation set?**  
The data used to guide model and hyperparameter choices.

**Q9. What is the test set?**  
A held-out set used for final evaluation after model choices are complete.

**Q10. Why should the test set remain untouched?**  
Repeatedly using it for decisions makes the final performance estimate optimistic.

**Q11. What is stratified splitting?**  
A split that tries to preserve class proportions across subsets.

**Q12. What is group splitting?**  
A split that keeps related samples, such as frames from one video, in the same subset.

**Q13. When should we use a time-based split?**  
When predicting future events from time-ordered data.

**Q14. What is data leakage?**  
Using information during training or evaluation that would not legitimately be available at prediction time.

**Q15. Give an example of preprocessing leakage.**  
Calculating normalization statistics using both training and test data.

**Q16. Why is duplicate leakage dangerous?**  
Near-identical examples across training and test can make performance appear better than true generalization.

**Q17. What is distribution shift?**  
A difference between the data distribution used during development and the data distribution encountered in deployment.

**Q18. Why are group splits important in medical datasets?**  
Multiple images from one patient are correlated. Patient-level splitting tests generalization to unseen patients.

**Q19. Why should image masks use nearest-neighbor resizing?**  
A discrete class-ID mask should not acquire blended or invalid class values between categories.

**Q20. What should be done before fitting a scaler?**  
Split the data first, fit the scaler on training data only, and apply the fitted scaler to other subsets.

## 27. Day 8 revision sheet

| Concept | Remember |
|---|---|
| Dataset | Collection of samples |
| Sample | One example / observation |
| Feature | Input information |
| Label / target | Correct output |
| X | Input feature matrix |
| y | Target values |
| Shape of X | (number_of_samples, number_of_features) |
| Training set | Fit model parameters |
| Validation set | Tune model choices |
| Test set | Final evaluation |
| Stratified split | Preserve class proportions |
| Group split | Keep related samples together |
| Time split | Train on past, test on future |
| Data leakage | Unavailable information influences training/evaluation |
| Preprocessing leakage | Fit transformations using test data |
| Distribution shift | Development and deployment data differ |
| Segmentation target | Pixel-level mask |
| Mask resizing | Nearest-neighbor for discrete class IDs |

## 28. Completion checklist

- [ ] I can explain what a dataset and sample are.
- [ ] I can distinguish features from labels.
- [ ] I can write a simple X matrix and y vector.
- [ ] I understand training, validation and test sets.
- [ ] I can calculate split sizes for a given ratio.
- [ ] I can create a random train/test split.
- [ ] I understand why stratification is useful.
- [ ] I understand why related samples need group-based splitting.
- [ ] I understand why time-series data needs time-aware splitting.
- [ ] I can explain data leakage with at least three examples.
- [ ] I know why preprocessing must be fitted on training data only.
- [ ] I can design a patient- or video-level split for a segmentation dataset.
- [ ] I understand why image and mask transformations must stay aligned.

**Completion rule:** Try to solve the assignments before reading the solutions. Be able to explain why a split strategy is correct for the data, not just how to call a scikit-learn function.

**Next lesson:** Day 9 — continue the Machine Learning fundamentals roadmap.
