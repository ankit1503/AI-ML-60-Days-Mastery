# Day 07 — Supervised, Unsupervised, and Reinforcement Learning

**Study time:** 2–3 hours · **Level:** Beginner to intermediate

## Learning outcomes
By the end, you should be able to explain and apply the key ideas in this lesson, implement the small example, and connect the topic to an image-segmentation product pipeline.

## 1. Core concepts
Supervised learning uses labeled input-target pairs. Unsupervised learning discovers structure without explicit target labels. Reinforcement learning trains an agent through actions and rewards. Choose the paradigm based on the available feedback and objective.

## 2. Worked example / key equation
Supervised objective: learn fθ(x)≈y by minimizing average loss (1/N)ΣL(fθ(xᵢ),yᵢ).

## 3. Hands-on implementation
Run this example and change the inputs. Install the required package if needed (NumPy, Pandas, scikit-learn, or PyTorch as imported).

```python
# A tiny supervised dataset
X = [[0], [1], [2], [3]]
y = [0, 2, 4, 6]  # target relationship y=2x
# A model should learn the mapping from examples.
```

## 4. Practical exercises
1. For spam detection, customer grouping, and game-playing, identify the learning paradigm and explain what feedback is available.

## 5. Connection to computer vision and SAM
These foundations appear throughout a segmentation system: images and embeddings are tensors; encoders are neural networks; training uses losses and gradients; inference executes the learned model; evaluation compares predicted masks with target masks. Keep track of tensor shapes, data preprocessing, and the distinction between training and deployment.

## 6. Interview questions and answers
**Q1. What is supervised learning?**
Learning from labeled input-target examples.

**Q2. What is classification?**
Predicting a discrete class.

**Q3. What is regression?**
Predicting a continuous value.

**Q4. What is unsupervised learning?**
Finding structure without supplied target labels.

**Q5. Give an unsupervised example.**
Customer clustering or dimensionality reduction.

**Q6. What is reinforcement learning?**
Learning actions through reward feedback.

**Q7. What is an agent?**
The learner that takes actions in an environment.

**Q8. What is a reward?**
Scalar feedback describing an outcome.

**Q9. Can a problem use multiple paradigms?**
Yes, for example self-supervised pretraining followed by supervised fine-tuning.

**Q10. Which paradigm fits labeled segmentation masks?**
Supervised learning.

## 7. Self-check
- [ ] I can explain the main idea without reading the notes.
- [ ] I can work through the example by hand or explain each code line.
- [ ] I completed the practical exercises.
- [ ] I can explain one real application in a vision or mobile-inference pipeline.

**Completion rule:** Aim for at least 8/10 confidence. If not, repeat the lesson and write down the confusing point before moving on.

**Next lesson:** Continue to Day 08 in the roadmap.


---

# Day 7 — Complete classroom lesson: Types of Machine Learning

> **Formula readability:** Equations are written in plain text and explained with numerical examples. They do not depend on LaTeX rendering in GitHub.

## 8. First understand what machine learning is

Traditional programming asks a developer to write rules. Machine learning uses examples and an optimization process to learn patterns that help make predictions or decisions.

Imagine we want to identify whether an image contains a cat.

**Traditional programming approach**
- Write rules such as: look for pointed ears, whiskers, eye shape and other visual patterns.
- Real images vary enormously, so writing all rules manually is difficult.

**Machine learning approach**
- Provide many example images.
- If labels are available, show which images contain cats.
- A learning algorithm adjusts a model so its predictions become more accurate.
- The trained model can predict on images it has not seen before.

A model is a mathematical function with adjustable parameters.

    prediction = model(input, parameters)

Training tries to find parameter values that make predictions useful.

## 9. The three major learning paradigms

The main difference is the kind of feedback available to the learning algorithm.

![Three machine learning paradigms](images/learning-paradigms.svg)

| Paradigm | What data or feedback is available? | Main goal | Example |
|---|---|---|---|
| Supervised | Input and correct target label | Predict the target | Spam detection |
| Unsupervised | Inputs, without supplied target labels | Discover structure | Customer grouping |
| Reinforcement | Actions, environment feedback and rewards | Learn a good strategy | Game-playing agent |

A problem's real solution can combine more than one paradigm. The categories are ways to understand the learning signal, not rigid boxes that every project must fit into.

## 10. Supervised learning — learn from examples with answers

Supervised learning uses examples where the correct answer is already known.

Think of a teacher showing a student:
- This image is a cat.
- This image is a dog.
- This email is spam.
- This house sold for this price.

Each example has an input and a target.

    X = inputs / features
    y = correct targets / labels

The model learns a mapping:

    predicted_y = model(X)

The prediction is compared with the correct answer. The difference is measured by a loss function.

### 10.1 A tiny example

Suppose we have these examples:

| Study hours (input X) | Exam score (target y) |
|---:|---:|
| 1 | 20 |
| 2 | 40 |
| 3 | 60 |
| 4 | 80 |

The pattern is:

    score = 20 * study_hours

The model should learn that more study hours are associated with a higher score in this tiny artificial dataset.

A simple model could be:

    predicted_score = w * study_hours + b

Where:
- w is the weight or slope.
- b is the bias or intercept.

If w = 20 and b = 0:

    study_hours = 3
    predicted_score = 20 * 3 + 0
                    = 60

The model prediction matches the target in this example.

In real datasets, the relationship is usually noisier and more complicated.

### 10.2 How supervised learning works

![Supervised learning workflow](images/supervised-workflow.svg)

1. Collect input-target examples.
2. Split data into training, validation and test sets.
3. Choose a model.
4. Run the inputs through the model.
5. Compare predictions with labels using a loss function.
6. Calculate gradients and update model parameters.
7. Repeat over training batches and epochs.
8. Evaluate on data not used to fit the parameters.

A simplified training objective:

    average_loss =
        (loss_1 + loss_2 + ... + loss_N) / N

Where N is the number of training examples and each loss measures one prediction error.

More compactly:

    average_loss = sum_of_example_losses / N

The training process tries to minimize this average loss.

### 10.3 Two common supervised tasks

**A. Classification**

Classification predicts a category.

Examples:
- Email: spam or not spam.
- Photo: cat, dog or bird.
- Medical image: finding a particular visual category.
- Segmentation: predict a class for each pixel.

A classification model may output probabilities:

    P(cat) = 0.80
    P(dog) = 0.15
    P(bird) = 0.05

The predicted class is the one with the largest probability: cat.

For multi-class classification, probabilities commonly sum to approximately one:

    P(cat) + P(dog) + P(bird) = 1

This is a probability distribution over the possible classes.

**B. Regression**

Regression predicts a numeric quantity.

Examples:
- House price.
- Delivery time.
- Temperature.
- Demand forecast.

Example:

    actual_house_price = 5000000
    predicted_house_price = 4800000

The prediction error is:

    error = predicted - actual
          = 4800000 - 5000000
          = -200000

Regression output is numeric rather than a category.

### 10.4 A small supervised-learning program

This example learns a straight-line relationship using scikit-learn.

~~~python
import numpy as np
from sklearn.linear_model import LinearRegression

# Input must be 2-D: rows are examples, columns are features.
X = np.array([[1], [2], [3], [4]], dtype=float)

# Target value for each row.
y = np.array([20, 40, 60, 80], dtype=float)

model = LinearRegression()
model.fit(X, y)

predictions = model.predict([[5]])

print("Weight:", model.coef_[0])
print("Bias:", model.intercept_)
print("Prediction for 5 hours:", predictions[0])
~~~

Expected output (approximately):

~~~text
Weight: 20.0
Bias: 0.0
Prediction for 5 hours: 100.0
~~~

Understand every important line:

- \`np.array(...)\`: creates the input and target arrays.
- \`X\`: input features. It has shape (4, 1): four examples and one feature.
- \`y\`: one target for each example.
- \`LinearRegression()\`: creates a linear regression model.
- \`fit(X, y)\`: learns model parameters from examples.
- \`coef_\`: learned weight values.
- \`intercept_\`: learned bias.
- \`predict(...)\`: predicts for new input data.

This is a deliberately simple dataset where the relationship is exact. Real data will not usually fit a perfect straight line.

## 11. Unsupervised learning — discover patterns without supplied answers

Unsupervised learning receives input data but does not receive the target labels that we want to predict.

Imagine a shop has information about 10,000 customers:
- Number of visits.
- Average order amount.
- Product categories viewed.
- Purchase frequency.

The shop does not provide a label such as “budget customer” or “premium customer.” An algorithm can group customers with similar behaviour.

The algorithm discovers structure in the input data.

### 11.1 Clustering

Clustering groups similar examples together.

A popular algorithm is K-means.

Suppose we have points representing customers by:

    X = [average_monthly_spend, visits_per_month]

K-means tries to divide the points into K groups.

The steps are:

1. Choose the number of clusters K.
2. Initialize K cluster centers.
3. Assign every point to its nearest center.
4. Recalculate each center as the average of the points assigned to it.
5. Repeat assignment and center updates until the result stabilizes or a stopping condition is reached.

A cluster center, also called a centroid, is the mean of its assigned points.

For one-dimensional points 2, 4 and 6:

    centroid = (2 + 4 + 6) / 3
             = 4

For two-dimensional points, calculate the mean separately for each feature.

### 11.2 K-means objective

K-means tries to reduce the total squared distance from each point to its assigned cluster center.

Plain-text formula:

    total_cluster_error =
        sum_over_points(distance(point, assigned_centroid)^2)

This is often called within-cluster sum of squares or inertia in K-means implementations.

The distance in ordinary K-means is usually Euclidean distance.

For two points:

    A = (x1, y1)
    B = (x2, y2)

    distance(A, B) =
        square_root((x2 - x1)^2 + (y2 - y1)^2)

Example:

    A = (1, 2)
    B = (4, 6)

    distance = square_root((4-1)^2 + (6-2)^2)
             = square_root(9 + 16)
             = square_root(25)
             = 5

### 11.3 K-means example using scikit-learn

~~~python
import numpy as np
from sklearn.cluster import KMeans

# Each row is one customer:
# [monthly_spend, visits_per_month]
X = np.array([
    [10, 1],
    [12, 2],
    [11, 1],
    [80, 8],
    [85, 9],
    [90, 8]
], dtype=float)

model = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

model.fit(X)

print("Cluster assignment:", model.labels_)
print("Cluster centers:")
print(model.cluster_centers_)
~~~

The exact cluster IDs can be 0 or 1 in either order. Cluster number 0 does not inherently mean “low spending”; it is just an identifier.

The centers should be near the low-spend group and the high-spend group.

Important functions:
- \`KMeans(n_clusters=2)\`: asks the algorithm to create two groups.
- \`random_state=42\`: makes initialization more repeatable.
- \`n_init=10\`: runs the algorithm with multiple initializations and keeps a good result.
- \`fit(X)\`: discovers clusters from the input features.
- \`labels_\`: cluster ID assigned to each row.
- \`cluster_centers_\`: learned centroids.

**Important:** K-means uses distance. Features with very different scales can dominate that distance. Scaling may be necessary before clustering.

### 11.4 Dimensionality reduction

Sometimes each example contains hundreds or thousands of features.

For example, an image embedding might contain 768 numbers. It can be difficult to visualize or inspect all dimensions.

Dimensionality reduction transforms data into a smaller number of dimensions while trying to preserve useful structure.

One common technique is PCA: Principal Component Analysis.

Conceptually, PCA:
1. Centers the data around its mean.
2. Finds directions along which the data varies most.
3. Ranks those directions by explained variance.
4. Projects data onto a selected number of directions.

If we reduce 100 features to 2:

    original_shape = (number_of_samples, 100)
    reduced_shape = (number_of_samples, 2)

This can help visualize high-dimensional data. Reducing dimensions can lose information, so two-dimensional plots should not be treated as a perfect representation of all relationships.

~~~python
import numpy as np
from sklearn.decomposition import PCA

X = np.array([
    [2.0, 4.0, 6.0],
    [3.0, 5.0, 7.0],
    [8.0, 9.0, 10.0],
    [9.0, 10.0, 11.0]
])

pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X)

print("Original shape:", X.shape)
print("Reduced shape:", X_reduced.shape)
print("Explained variance ratio:", pca.explained_variance_ratio_)
~~~

### 11.5 Anomaly detection

Anomaly detection tries to identify unusual examples.

Examples:
- Unusual credit-card transactions.
- A manufacturing defect.
- A corrupted image.
- A sensor suddenly reporting impossible values.

Anomaly detection can be unsupervised, semi-supervised or supervised depending on what examples and labels are available.

Do not assume every unusual data point is an error. It may be a rare but valid event.

## 12. Reinforcement learning — learn through actions and rewards

Reinforcement learning (RL) is different from the previous two paradigms.

An agent interacts with an environment:
- It observes the current state.
- It chooses an action.
- The environment changes.
- The agent receives a reward and a new state.
- It learns which actions lead to better future outcomes.

Examples:
- A game-playing agent.
- A robot learning to move.
- A traffic-signal controller.
- A simulated resource-allocation system.

![Reinforcement learning feedback loop](images/reinforcement-loop.svg)

### 12.1 Understand the five important terms

**Agent:** the learner or decision-maker.

**Environment:** the world in which the agent operates.

**State:** information describing the current situation.

**Action:** a choice the agent can make.

**Reward:** a numeric signal describing how useful or harmful an outcome was.

Example: a robot in a room.

| Term | Example |
|---|---|
| Agent | Robot controller |
| Environment | Room |
| State | Robot position and nearby obstacles |
| Action | Move forward or turn |
| Reward | Positive for reaching destination, negative for collision |

### 12.2 The interaction loop

    1. Agent receives state.
    2. Agent chooses action.
    3. Environment applies action.
    4. Environment returns reward and next state.
    5. Agent updates its learning strategy.
    6. Repeat.

### 12.3 Policy

A policy is the agent's strategy for choosing actions.

Plain-text notation:

    action = policy(state)

A deterministic policy chooses a specific action for a state. A stochastic policy gives probabilities for possible actions.

For example:

    P(move_left | current_state) = 0.7
    P(move_right | current_state) = 0.3

The probabilities describe how likely the policy is to choose each action in that state.

### 12.4 Why immediate reward is not enough

Suppose a robot can:
- Take a short route that gives +2 now but leads to a dead end.
- Take a longer route that gives 0 now but eventually gives +20.

A good agent should consider future rewards, not only the immediate reward.

The discounted return is:

    return =
        reward_1
        + gamma * reward_2
        + gamma^2 * reward_3
        + ...

Here:
- reward_1 is the immediate reward.
- reward_2 is the next reward.
- gamma is the discount factor, usually between 0 and 1.
- Higher powers of gamma reduce the weight of distant rewards.

Example:

    rewards = 2, 10
    gamma = 0.9

    return = 2 + (0.9 * 10)
           = 11

The agent values the future reward, but discounts it.

### 12.5 Exploration versus exploitation

The agent faces a trade-off:

- Exploration: try actions to learn what happens.
- Exploitation: choose an action currently believed to be best.

If it only exploits, it may never discover a better strategy. If it only explores, it may not use what it has learned.

A simple strategy is epsilon-greedy:
- With probability epsilon, choose a random action.
- Otherwise, choose the currently best-known action.

### 12.6 A tiny reinforcement-learning example

This is a conceptual one-state, two-action example. It demonstrates how action values can be updated from rewards; it is not a full environment or production RL agent.

~~~python
import random

random.seed(42)

# Estimated value for each action.
action_values = {
    "left": 0.0,
    "right": 0.0
}

# Rewards returned by our toy environment.
reward_table = {
    "left": 1.0,
    "right": 5.0
}

epsilon = 0.2
learning_rate = 0.1

for step in range(30):
    # Explore with probability epsilon.
    if random.random() < epsilon:
        action = random.choice(["left", "right"])
    else:
        action = max(action_values, key=action_values.get)

    reward = reward_table[action]

    # Incremental value update.
    old_value = action_values[action]
    new_value = old_value + learning_rate * (reward - old_value)
    action_values[action] = new_value

print(action_values)
~~~

What is happening?
- The agent has two actions.
- The environment gives a reward for each action.
- The agent estimates the value of each action.
- It sometimes explores randomly.
- Over time, the estimated value of the better action should increase.

The update is:

    new_value =
        old_value + learning_rate * (reward - old_value)

The quantity:

    reward - old_value

is the prediction error in this simple example.

This example has no changing state and no delayed reward. Real RL algorithms often need to estimate long-term return and handle much more complex environments.

## 13. Compare all three paradigms using one image example

Suppose you have 10,000 photos.

**Supervised approach**
- Each image has a label such as cat, dog or bird.
- Train a classifier to predict the label for a new image.

**Unsupervised approach**
- Images have no class labels.
- Extract image features or embeddings.
- Group visually similar images into clusters.

**Reinforcement-learning approach**
- An agent interacts with a visual environment.
- It chooses actions based on observations.
- It receives rewards based on outcomes.

The same type of raw input can be used in different learning paradigms. What changes is the learning signal and objective.

## 14. Hybrid approaches you should know

Real projects often combine paradigms.

### 14.1 Self-supervised learning

The system creates a learning signal from the data itself rather than requiring a human to label every example.

For example:
- Hide part of an input and ask a model to predict the missing part.
- Create two views of an image and train representations to be consistent.

The data provides the training signal through a designed pretext task.

### 14.2 Semi-supervised learning

Use a small labeled dataset together with a larger unlabeled dataset.

Example:

    labeled_images = 1000
    unlabeled_images = 50000

The training approach uses both sources of data. The unlabeled data can help, but it must be used carefully because incorrect pseudo-labels can reinforce errors.

### 14.3 Transfer learning

Start from a model already trained on a large dataset, then adapt it to a new task.

For example:
- Start with a pretrained image encoder.
- Replace or add a task-specific prediction head.
- Fine-tune some or all of the model using a smaller task-specific dataset.

This is especially useful when labeling every training image from scratch would be expensive.

### 14.4 How this relates to SAM

A segmentation model can use multiple ideas:
- Self-supervised or supervised pretraining to learn image representations.
- Supervised training using images and masks.
- Transfer learning from pretrained image encoders.
- Human prompts or corrections in an interactive workflow.

For ordinary SAM-style segmentation training with ground-truth masks, the image is the input and the mask is the target. That is a supervised learning signal.

## 15. How to choose the right paradigm

Ask these questions:

1. Do I have correct labels for examples?
   - Yes: supervised learning may fit.
2. Do I mainly want to discover groups or structure?
   - Yes: unsupervised learning may fit.
3. Does a system make sequential decisions and receive rewards?
   - Yes: reinforcement learning may fit.
4. Do I have only a small number of labels but lots of raw data?
   - Consider semi-supervised or self-supervised approaches.
5. Do I have a pretrained model that solves a related task?
   - Consider transfer learning.

Do not choose reinforcement learning just because a task involves making a decision. It is most useful when actions affect future states and reward feedback is central to the problem.

## 16. Common mistakes

1. **Thinking supervised learning always means classification:** regression is supervised too.
2. **Thinking unsupervised means no learning signal of any kind:** it means no supplied target labels for the main objective; the algorithm still has an objective.
3. **Assuming clusters have natural names:** cluster IDs are arbitrary until interpreted.
4. **Choosing K-means without considering feature scales:** large-scale features can dominate distances.
5. **Treating every anomaly as an error:** rare events may be valid.
6. **Confusing reward with a correct label:** RL reward is feedback about outcomes, often delayed.
7. **Optimizing only immediate reward:** long-term return may matter more.
8. **Ignoring exploration:** an agent may never discover better actions.
9. **Assuming all AI systems use RL:** many useful products use supervised or unsupervised learning.
10. **Assuming one paradigm must be used alone:** pretraining, fine-tuning and other hybrid methods are common.

## 17. Assignments with complete solutions

### Assignment 1 — identify the paradigm

Choose supervised, unsupervised or reinforcement learning.

A. Predict house prices from historical examples with known prices.  
B. Group customers by shopping behaviour without group labels.  
C. Train a robot to navigate using rewards.  
D. Classify emails using examples marked spam or not spam.

Solutions:

- A: Supervised regression.
- B: Unsupervised clustering.
- C: Reinforcement learning.
- D: Supervised classification.

### Assignment 2 — classification or regression?

A. Predict whether an image contains a dog.  
B. Predict the selling price of a house.  
C. Predict tomorrow's temperature.  
D. Predict whether a transaction is fraudulent.

Solutions:

- A: Classification.
- B: Regression.
- C: Regression.
- D: Classification.

### Assignment 3 — calculate a linear prediction

Given:

    predicted_y = w*x + b
    w = 3
    b = 2
    x = 5

Solution:

    predicted_y = 3*5 + 2
                = 17

### Assignment 4 — calculate a cluster centroid

Three one-dimensional points belong to one cluster:

    2, 4, 9

Solution:

    centroid = (2 + 4 + 9) / 3
             = 15 / 3
             = 5

### Assignment 5 — calculate Euclidean distance

Given:

    A = (1, 2)
    B = (4, 6)

Solution:

    distance = square_root((4-1)^2 + (6-2)^2)
             = square_root(9 + 16)
             = square_root(25)
             = 5

### Assignment 6 — calculate discounted return

Given:

    reward_1 = 3
    reward_2 = 10
    gamma = 0.5

Solution:

    return = reward_1 + gamma*reward_2
           = 3 + 0.5*10
           = 8

### Assignment 7 — calculate a value update

Given:

    old_value = 2
    reward = 6
    learning_rate = 0.25

Update rule:

    new_value = old_value
                + learning_rate*(reward - old_value)

Solution:

    new_value = 2 + 0.25*(6 - 2)
              = 2 + 1
              = 3

### Assignment 8 — run K-means

~~~python
import numpy as np
from sklearn.cluster import KMeans

X = np.array([[1], [2], [3], [10], [11], [12]])

model = KMeans(n_clusters=2, random_state=42, n_init=10)
model.fit(X)

print(model.labels_)
print(sorted(model.cluster_centers_.flatten()))
~~~

The exact cluster IDs may be swapped. The centers should be close to 2 and 11.

## 18. Interview questions and answers

**Q1. What are the three major learning paradigms?**  
Supervised, unsupervised and reinforcement learning.

**Q2. What is supervised learning?**  
Learning a mapping from inputs to known target labels using labeled examples.

**Q3. What is the difference between classification and regression?**  
Classification predicts categories; regression predicts numeric values.

**Q4. What is unsupervised learning?**  
Learning patterns or structure from inputs without supplied target labels.

**Q5. What is clustering?**  
Grouping examples based on similarity.

**Q6. What is K-means?**  
An algorithm that assigns points to K clusters and updates cluster centers to reduce within-cluster squared distances.

**Q7. What is a centroid?**  
The mean position of the points assigned to a cluster.

**Q8. Why is feature scaling important for K-means?**  
Because distance calculations can be dominated by features with larger numeric scales.

**Q9. What is dimensionality reduction?**  
Transforming data into fewer dimensions while trying to retain useful information.

**Q10. What is PCA?**  
A linear dimensionality-reduction technique that projects data onto directions of high variance.

**Q11. What is anomaly detection?**  
Identifying examples that differ substantially from expected patterns.

**Q12. What is reinforcement learning?**  
Learning a strategy through interaction, actions and reward feedback.

**Q13. What is an agent?**  
The decision-maker that observes states and chooses actions.

**Q14. What is a policy?**  
A rule or probability distribution that selects actions based on states.

**Q15. What is the reward?**  
A numeric feedback signal describing an outcome.

**Q16. What is the discount factor?**  
A value that controls how much future rewards contribute to current return.

**Q17. What is exploration versus exploitation?**  
Exploration tries actions to learn; exploitation uses the best-known action.

**Q18. What is self-supervised learning?**  
Learning representations using training targets or signals constructed from the data itself.

**Q19. What is semi-supervised learning?**  
Learning from a combination of labeled and unlabeled examples.

**Q20. Which paradigm is commonly used to train a segmentation model with ground-truth masks?**  
Supervised learning, because the target mask supplies the desired output.

## 19. Day 7 revision sheet

| Concept | Remember |
|---|---|
| Supervised | Inputs + known target labels |
| Unsupervised | Inputs without supplied target labels |
| Reinforcement | Actions + environment feedback + rewards |
| Classification | Predict a category |
| Regression | Predict a numeric value |
| Clustering | Group similar examples |
| K-means | Assign points to K centroids |
| Centroid | Mean location of cluster points |
| PCA | Project data onto fewer dimensions |
| Anomaly detection | Find unusual examples |
| Agent | Learner / decision-maker |
| Environment | World the agent interacts with |
| State | Current situation information |
| Action | Choice made by agent |
| Reward | Numeric outcome feedback |
| Policy | Strategy for choosing actions |
| Exploration | Try actions to learn |
| Exploitation | Use the best-known action |
| Self-supervised | Create learning signal from data |
| Semi-supervised | Use labeled and unlabeled data |
| Transfer learning | Adapt a pretrained model |

## 20. Completion checklist

- [ ] I can explain the difference between supervised, unsupervised and reinforcement learning.
- [ ] I can distinguish classification from regression.
- [ ] I can explain the input, target, prediction and loss in supervised learning.
- [ ] I understand the purpose of clustering and K-means.
- [ ] I can calculate a simple centroid and Euclidean distance.
- [ ] I understand dimensionality reduction and PCA at a high level.
- [ ] I can explain agent, environment, state, action, reward and policy.
- [ ] I understand exploration versus exploitation.
- [ ] I can explain self-supervised, semi-supervised and transfer learning.
- [ ] I can explain why training a segmentation model with masks is supervised learning.

**Next lesson:** Day 8 — Datasets, Features, Labels and Data Splits.
