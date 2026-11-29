# Hyperparameter Tuning in Deep Learning (DL)

## 1. Introduction

**Hyperparameter tuning** is the process of finding the best combination of hyperparameters that allows a deep learning model to achieve better performance.

When training a neural network, we need to configure several values that control how the network learns. These values are called **hyperparameters**\.

For example, when training a neural network, we must decide\:

- How many hidden layers should the network have?
- How many neurons should each hidden layer contain?
- What learning rate should be used?
- Which optimizer should be selected?
- How many epochs should the model train?
- What batch size should be used?
- What dropout rate should be applied?

Choosing appropriate values for these parameters can significantly improve the model's accuracy, convergence speed, and generalization ability.

### Example

Suppose we are training a neural network for classification.

We try three different learning rates\:

| Experiment | Learning rate | Validation accuracy |
|--------|--------|--------|
| 1 | 0.1 | 72% |
| 2 | 0.01 | 89% |
| 3 | 0.001 | 94% |

In this example, a learning rate of `0.001` produces the best validation accuracy among the three experiments.

This process of experimenting with different hyperparameter values and selecting the best-performing combination is called hyperparameter tuning.

**Important\:** Hyperparameters are set before or during training, whereas model parameters (weights and biases) are learned automatically through backpropagation and optimization.

---

## 2. Parameters vs Hyperparameters

These two terms are often confused in deep learning.

| Model parameters | Hyperparameters |
|--------|--------|
| Learned automatically during training. | Set by the developer or tuning algorithm. |
| Updated through backpropagation. | Adjusted through experimentation or search algorithms. |
| Include weights and biases. | Include learning rate, batch size, epochs, etc. |
| Directly determine the learned mapping. | Control the learning process and model architecture. |

For example, in a neural network\:

- Weight $W$ is a model parameter.
- Bias $b$ is a model parameter.
- Learning rate is a hyperparameter.
- Number of hidden layers is a hyperparameter.

---

## 3. Important Hyperparameters in Deep Learning

There are several hyperparameters that influence the performance of a neural network.

### 3.1 Learning Rate

The learning rate controls how much the model's weights are updated during each optimization step.

It determines the step size taken by an optimizer while minimizing the loss function.

The weight update equation is\:

$$
W_{new}=W_{old}-\eta \frac{\partial L}{\partial W}
$$

Where\:

- $W_{new}$ \= Updated weight
- $W_{old}$ \= Previous weight
- $\eta$ \= Learning rate
- $L$ \= Loss function

**Effect of learning rate\:**

- Too high: The model may overshoot the optimal solution and fail to converge.
- Too low: Training becomes very slow and may get stuck making tiny improvements.
- Appropriate: The model converges efficiently toward a good solution.

Common learning rates\:

- 0.1
- 0.01
- 0.001
- 0.0001

### 3.2 Batch Size

Batch size determines how many training samples are processed before updating the model's weights.

For example, suppose the training dataset contains 1,000 samples.

If batch size is 100\:

$$
\text{Number of batches}=\frac{1000}{100}=10
$$

Therefore, the model performs 10 weight updates in one epoch.

Common batch sizes include\:

- 16
- 32
- 64
- 128
- 256

**Effect of batch size\:**

- Small batch size: Requires less memory but produces noisier gradient updates.
- Large batch size: Provides more stable gradient estimates but requires more memory.
- Appropriate batch size: Balances memory usage, training speed, and generalization.

### 3.3 Number of Epochs

An epoch represents one complete pass through the entire training dataset.

For example, if a model is trained for 50 epochs, it processes the entire training dataset 50 times.

**Effect\:**

- Too few epochs: The model may underfit.
- Too many epochs: The model may overfit.
- Appropriate epochs: The model learns useful patterns without unnecessarily continuing training.

Early stopping can be used to stop training when validation performance stops improving.

### 3.4 Number of Hidden Layers

A hidden layer is a layer between the input and output layers of a neural network.

The number of hidden layers determines the depth of the neural network.

For example\:

- 1 hidden layer: Shallow neural network.
- 3 hidden layers: Deeper neural network.
- 10 hidden layers: Deep neural network.

**Effect\:**

- Too few layers: The model may fail to learn complex patterns.
- Too many layers: The model may become computationally expensive and harder to train.
- Appropriate layers: Provide sufficient learning capacity for the problem.

### 3.5 Number of Neurons

Neurons are the computational units present inside a neural network layer.

For example\:

```python
model = Sequential([
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])
```

Here\:

- First hidden layer contains 128 neurons.
- Second hidden layer contains 64 neurons.
- Output layer contains 1 neuron.

**Effect\:**

- Too few neurons: The network may underfit.
- Too many neurons: The network may overfit and require more computation.
- Appropriate neurons: Help the model learn complex relationships.

### 3.6 Optimizer

An optimizer determines how the model's weights are updated to minimize the loss function.

Common optimizers include\:

- SGD (Stochastic Gradient Descent)
- Momentum
- RMSprop
- AdaGrad
- Adam
- AdamW

Different optimizers have different learning characteristics.

For example, Adam combines momentum and adaptive learning-rate techniques, making it a popular default choice for many deep learning problems.

### 3.7 Dropout Rate

Dropout is a regularization technique used to reduce overfitting.

It randomly disables a fraction of neurons during training.

For example\:

```python
Dropout(0.3)
```

This means approximately 30% of the selected layer's activations are dropped during each training step.

Common dropout values\:

- 0.2
- 0.3
- 0.5

**Effect\:**

- Too little dropout: May not sufficiently reduce overfitting.
- Too much dropout: May cause underfitting.
- Appropriate dropout: Improves generalization.

### 3.8 Activation Function

An activation function introduces non-linearity into a neural network.

Common activation functions include\:

- ReLU
- Sigmoid
- Tanh
- Leaky ReLU
- Softmax

The selection depends on the architecture and problem.

For example\:

- ReLU is commonly used in hidden layers.
- Sigmoid is commonly used for binary classification output.
- Softmax is commonly used for multiclass classification output.

### 3.9 Weight Initialization

Weight initialization determines the initial values assigned to the weights of a neural network.

Common initialization techniques include\:

- Random initialization
- Xavier/Glorot initialization
- He initialization

Proper initialization helps prevent vanishing and exploding gradients and improves training convergence.

### 3.10 Regularization Parameter

Regularization reduces overfitting by penalizing unnecessarily large weights.

Common techniques include\:

- L1 regularization
- L2 regularization
- Dropout
- Early stopping

For example, L2 regularization adds a penalty proportional to the squared magnitude of the weights to the loss function.

$$
L_{total}=L_{original}+\lambda\sum W^2
$$

Here, $\lambda$ controls the regularization strength.

---

## 4. Techniques Used for Hyperparameter Tuning

Different techniques can be used to find the best hyperparameter combination.

### 4.1 Manual Search

Manual search is a method in which the developer manually selects different hyperparameter values, trains the model, and compares the results.

For example\:

```python
learning_rates = [0.1, 0.01, 0.001]
batch_sizes = [16, 32, 64]

for lr in learning_rates:
    for batch in batch_sizes:
        print("Learning Rate:", lr)
        print("Batch Size:", batch)
        # Train and evaluate model
```

The developer observes the validation performance and selects the best combination.

**Advantages\:**

- Easy to understand and implement.
- Provides control over experiments.
- Useful for small models.

**Disadvantages\:**

- Time-consuming.
- Requires manual experimentation.
- Not practical for a large number of hyperparameters.

### 4.2 Grid Search

Grid search is a hyperparameter tuning technique that evaluates every possible combination of predefined hyperparameter values.

For example, suppose we want to tune\:

- Learning rate: 0.1, 0.01, 0.001
- Batch size: 16, 32
- Number of hidden neurons: 32, 64

The total number of combinations is\:

$$
3\times2\times2=12
$$

Therefore, the model will be trained and evaluated 12 times.

**Advantages\:**

- Systematic and straightforward.
- Evaluates all specified combinations.
- Can find the best combination within the selected search space.

**Disadvantages\:**

- Computationally expensive.
- Becomes inefficient when many hyperparameters are involved.
- May waste time evaluating poor combinations.

### 4.3 Random Search

Random search selects random combinations of hyperparameter values from predefined ranges.

Unlike grid search, it does not evaluate every possible combination.

Example\:

```python
import random

learning_rates = [0.1, 0.01, 0.001, 0.0001]
batch_sizes = [16, 32, 64, 128]
dropout_rates = [0.2, 0.3, 0.4, 0.5]

for i in range(10):
    lr = random.choice(learning_rates)
    batch = random.choice(batch_sizes)
    dropout = random.choice(dropout_rates)

    print(lr, batch, dropout)
```

The algorithm randomly selects 10 combinations for experimentation.

**Advantages\:**

- More efficient than grid search in many high-dimensional search spaces.
- Can explore a wider range of values.
- Easy to implement.

**Disadvantages\:**

- May not explore the best combination.
- Results can vary between runs.
- Requires deciding the number of trials.

### 4.4 Bayesian Optimization

Bayesian optimization is an intelligent hyperparameter tuning technique that uses previous experimental results to determine which hyperparameter combination should be tested next.

Instead of randomly selecting values, it builds a probabilistic model of the relationship between hyperparameters and model performance.

**Working process\:**

1. Select an initial set of hyperparameter combinations.
2. Train the model using those combinations.
3. Evaluate their validation performance.
4. Build a probabilistic model using the observed results.
5. Predict which combination is likely to produce better performance.
6. Test the selected combination.
7. Update the model and repeat the process.

**Advantages\:**

- Reduces unnecessary experiments.
- Uses previous results intelligently.
- Useful when model training is computationally expensive.

**Disadvantages\:**

- More complex to implement.
- Requires additional computational overhead.
- May become difficult in very high-dimensional search spaces.

### 4.5 Hyperband

Hyperband is a hyperparameter optimization technique that allocates computational resources efficiently.

It initially trains many hyperparameter combinations for a small number of epochs and removes poorly performing configurations.

The remaining configurations receive more training resources.

**Working process\:**

1. Generate multiple hyperparameter configurations.
2. Train each configuration for a small number of epochs.
3. Evaluate validation performance.
4. Eliminate poorly performing configurations.
5. Allocate more training resources to promising configurations.
6. Continue until the best configuration is identified.

**Advantages\:**

- Saves computational resources.
- Eliminates poor configurations early.
- Useful when training deep learning models takes a long time.

### Comparison of Hyperparameter Tuning Techniques

| Technique | Working principle | Main advantage |
|--------|--------|--------|
| Manual Search | Developer selects values manually | Simple |
| Grid Search | Tests every combination | Systematic |
| Random Search | Tests random combinations | Efficient exploration |
| Bayesian Optimization | Uses previous results to guide search | Intelligent selection |
| Hyperband | Allocates resources to promising models | Faster experimentation |

---

## 5. General Steps in Hyperparameter Tuning

Hyperparameter tuning generally follows these steps\:

**Step 1: Prepare the Dataset**

Clean, preprocess, and divide the dataset.

**Step 2: Define the Model**

Choose the network architecture and loss function.

**Step 3: Select Hyperparameters**

Choose learning rate, batch size, epochs, dropout, etc.

**Step 4: Train the Model**

Train using the selected hyperparameter values.

**Step 5: Evaluate the Model**

Measure performance using validation data.

**Step 6: Adjust Hyperparameters**

Try new combinations based on the results.

**Step 7: Select the Best Model**

Choose the configuration with the best validation performance and evaluate it on test data.

**Important\:** We should use training data to learn model weights, validation data to tune hyperparameters, and test data only for final evaluation. Using test data repeatedly during tuning can cause data leakage and overly optimistic performance estimates.

---

# 6. Hyperparameter Tuning Using Keras

Keras provides several ways to tune hyperparameters. One popular library is **Keras Tuner**, which supports\:

- Random Search
- Hyperband
- Bayesian Optimization

Let's understand hyperparameter tuning using a practical example.

### Example: Binary Classification Using Keras Tuner

We will use the Breast Cancer Wisconsin dataset to build a neural network that classifies tumors as benign or malignant.

### Step 1: Install Required Libraries

```bash
pip install tensorflow keras-tuner scikit-learn pandas
```

### Step 2: Import Libraries and Prepare Dataset

```python
import tensorflow as tf
import keras_tuner as kt

from tensorflow import keras
from tensorflow.keras import layers

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
data = load_breast_cancer()

X = data.data
y = data.target

# Split training and test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Split training data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)
```

**Explanation\:**

- `load_breast_cancer()` loads the classification dataset.
- `train_test_split()` separates the training, validation, and test datasets.
- `StandardScaler()` standardizes the input features.
- The scaler is fitted only on training data to prevent data leakage.

### Step 3: Define the Hyperparameter Search Space

We create a function that builds a neural network using different hyperparameter values.

```python
def build_model(hp):

    model = keras.Sequential()

    # Input layer
    model.add(
        layers.Input(shape=(X_train.shape[1],))
    )

    # Tune number of hidden layers
    for i in range(
        hp.Int('num_layers', 1, 3)
    ):

        # Tune number of neurons
        units = hp.Choice(
            f'units_{i}',
            [32, 64, 128]
        )

        model.add(
            layers.Dense(
                units=units,
                activation='relu'
            )
        )

        # Tune dropout rate
        dropout = hp.Choice(
            f'dropout_{i}',
            [0.2, 0.3, 0.5]
        )

        model.add(
            layers.Dropout(dropout)
        )

    # Output layer
    model.add(
        layers.Dense(1, activation='sigmoid')
    )

    # Tune learning rate
    learning_rate = hp.Choice(
        'learning_rate',
        [0.01, 0.001, 0.0001]
    )

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model
```

**Explanation\:**

This function allows Keras Tuner to experiment with different configurations.

| Hyperparameter | Values tested |
|--------|--------|
| Number of hidden layers | 1, 2, 3 |
| Neurons | 32, 64, 128 |
| Dropout | 0.2, 0.3, 0.5 |
| Learning rate | 0.01, 0.001, 0.0001 |

The tuner automatically builds and evaluates models using different combinations.

### Step 4: Configure Random Search

```python
tuner = kt.RandomSearch(
    build_model,

    objective='val_accuracy',

    max_trials=10,

    executions_per_trial=1,

    directory='tuning_results',

    project_name='cancer_classification'
)
```

**Explanation\:**

- `build_model`\: Function used to create the model.
- `objective='val_accuracy'`\: Attempts to maximize validation accuracy.
- `max_trials=10`\: Tests up to 10 hyperparameter configurations.
- `executions_per_trial=1`\: Trains each configuration once.
- `directory`\: Stores tuning results.
- `project_name`\: Identifies the tuning experiment.

### Step 5: Perform Hyperparameter Tuning

```python
tuner.search(
    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=30,

    batch_size=32,

    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
    ]
)
```

During this process\:

1. Keras Tuner selects a hyperparameter combination.
2. Builds the neural network.
3. Trains the network.
4. Measures validation accuracy.
5. Repeats the process for other combinations.

Early stopping prevents unnecessary training when validation loss stops improving.

### Step 6: Get the Best Hyperparameters

```python
best_hp = tuner.get_best_hyperparameters(
    num_trials=1
)[0]

print("Best Hyperparameters:")

print(
    "Number of Layers:",
    best_hp.get('num_layers')
)

print(
    "Learning Rate:",
    best_hp.get('learning_rate')
)

for i in range(best_hp.get('num_layers')):
    print(
        f"Layer {i+1} Neurons:",
        best_hp.get(f'units_{i}')
    )

    print(
        f"Layer {i+1} Dropout:",
        best_hp.get(f'dropout_{i}')
    )
```

This displays the best-performing hyperparameter configuration found by the tuner.

### Step 7: Build and Evaluate the Best Model

```python
best_model = tuner.get_best_models(
    num_models=1
)[0]

test_loss, test_accuracy = best_model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)
```

The test dataset is used only after tuning to estimate the final model's generalization performance.

Note: The exact accuracy and selected hyperparameters may vary depending on TensorFlow/Keras versions and the tuning results.

---

# 7. Hyperparameter Tuning Using PyTorch

PyTorch does not provide a built-in hyperparameter tuner equivalent to Keras Tuner. However, we can perform hyperparameter tuning using\:

- Manual search
- Grid search
- Random search
- Optuna
- Ray Tune

For this example, we will implement **random search manually in PyTorch**\.

### Example: Binary Classification Using PyTorch

We will use the same Breast Cancer Wisconsin dataset.

### Step 1: Import Libraries

```bash
pip install torch scikit-learn numpy
```

```python
import torch
import torch.nn as nn
import torch.optim as optim

import numpy as np
import random

from torch.utils.data import TensorDataset, DataLoader

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
```

### Step 2: Prepare Dataset

```python
# Load dataset
data = load_breast_cancer()

X = data.data
y = data.target

# Split training and test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Split training data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# Standardize features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# Convert NumPy arrays into PyTorch tensors
X_train = torch.tensor(
    X_train, dtype=torch.float32
)

X_val = torch.tensor(
    X_val, dtype=torch.float32
)

X_test = torch.tensor(
    X_test, dtype=torch.float32
)

y_train = torch.tensor(
    y_train, dtype=torch.float32
).view(-1, 1)

y_val = torch.tensor(
    y_val, dtype=torch.float32
).view(-1, 1)

y_test = torch.tensor(
    y_test, dtype=torch.float32
).view(-1, 1)
```

### Step 3: Define the Neural Network

We create a neural network class that accepts hyperparameters such as the number of hidden layers, neurons, and dropout rate.

```python
class NeuralNetwork(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_layers,
        neurons,
        dropout
    ):

        super().__init__()

        layers_list = []

        previous_size = input_size

        # Create hidden layers
        for i in range(hidden_layers):

            layers_list.append(
                nn.Linear(previous_size, neurons)
            )

            layers_list.append(
                nn.ReLU()
            )

            layers_list.append(
                nn.Dropout(dropout)
            )

            previous_size = neurons

        # Output layer
        layers_list.append(
            nn.Linear(previous_size, 1)
        )

        self.network = nn.Sequential(*layers_list)

    def forward(self, x):

        return self.network(x)
```

**Explanation\:**

- `input_size`\: Number of input features.
- `hidden_layers`\: Number of hidden layers.
- `neurons`\: Number of neurons in each hidden layer.
- `dropout`\: Dropout probability.
- `nn.Linear()`\: Creates a fully connected layer.
- `nn.ReLU()`\: Applies the ReLU activation function.
- `nn.Dropout()`\: Applies dropout regularization.

The output layer produces a raw logit, so we will use `BCEWithLogitsLoss()` instead of applying sigmoid inside the model.

### Step 4: Define Hyperparameter Search Space

We specify the possible values for each hyperparameter.

```python
learning_rates = [0.01, 0.001, 0.0001]

batch_sizes = [16, 32, 64]

hidden_layers = [1, 2, 3]

neurons = [32, 64, 128]

dropout_rates = [0.2, 0.3, 0.5]
```

These values form the search space from which random combinations will be selected.

### Step 5: Define the Training Function

```python
def train_model(
    model,
    train_loader,
    val_loader,
    learning_rate,
    epochs=30
):

    criterion = nn.BCEWithLogitsLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_val_loss = float('inf')
    best_weights = None

    patience = 5
    counter = 0

    for epoch in range(epochs):

        # Training phase
        model.train()

        for X_batch, y_batch in train_loader:

            optimizer.zero_grad()

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            loss.backward()

            optimizer.step()

        # Validation phase
        model.eval()

        total_loss = 0

        with torch.no_grad():

            for X_batch, y_batch in val_loader:

                outputs = model(X_batch)

                loss = criterion(outputs, y_batch)

                total_loss += loss.item() * len(y_batch)

        val_loss = total_loss / len(val_loader.dataset)

        # Early stopping
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_weights = {
                k: v.detach().clone()
                for k, v in model.state_dict().items()
            }

            counter = 0

        else:

            counter += 1

        if counter >= patience:
            break

    model.load_state_dict(best_weights)

    return best_val_loss
```

**Explanation\:**

1. The model is trained using the training dataset.
2. The optimizer updates weights using backpropagation.
3. The validation dataset calculates validation loss.
4. The best model weights are saved.
5. Early stopping terminates training when validation loss does not improve for five consecutive epochs.

### Step 6: Perform Random Search

We randomly select different combinations of hyperparameters and evaluate their performance.

```python
best_loss = float('inf')
best_params = None
best_model = None

num_trials = 10

for trial in range(num_trials):

    # Randomly select hyperparameters
    lr = random.choice(learning_rates)

    batch_size = random.choice(batch_sizes)

    num_layers = random.choice(hidden_layers)

    num_neurons = random.choice(neurons)

    dropout = random.choice(dropout_rates)

    # Create DataLoaders
    train_dataset = TensorDataset(
        X_train, y_train
    )

    val_dataset = TensorDataset(
        X_val, y_val
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # Build model
    model = NeuralNetwork(
        input_size=X_train.shape[1],
        hidden_layers=num_layers,
        neurons=num_neurons,
        dropout=dropout
    )

    # Train and evaluate
    val_loss = train_model(
        model,
        train_loader,
        val_loader,
        learning_rate=lr,
        epochs=30
    )

    print(
        f"Trial {trial+1}: "
        f"LR={lr}, "
        f"Batch={batch_size}, "
        f"Layers={num_layers}, "
        f"Neurons={num_neurons}, "
        f"Dropout={dropout}, "
        f"Val Loss={val_loss:.4f}"
    )

    # Save best configuration
    if val_loss < best_loss:

        best_loss = val_loss

        best_params = {
            'learning_rate': lr,
            'batch_size': batch_size,
            'hidden_layers': num_layers,
            'neurons': num_neurons,
            'dropout': dropout
        }

        best_model = model
```

### Step 7: Display Best Hyperparameters

```python
print("\nBest Hyperparameters:")

for key, value in best_params.items():

    print(key, ":", value)

print("\nBest Validation Loss:", best_loss)
```

The program displays the hyperparameter combination that achieved the lowest validation loss.

### Step 8: Evaluate the Best Model

```python
best_model.eval()

with torch.no_grad():

    outputs = best_model(X_test)

    predictions = (
        torch.sigmoid(outputs) >= 0.5
    ).float()

    accuracy = (
        predictions.eq(y_test)
        .float()
        .mean()
    )

print(
    "Test Accuracy:",
    accuracy.item() * 100,
    "%"
)
```

**Explanation\:**

- `model.eval()` switches the model to evaluation mode.
- `torch.no_grad()` disables gradient calculation.
- `torch.sigmoid()` converts logits into probabilities.
- A threshold of 0.5 converts probabilities into binary predictions.
- Accuracy measures the proportion of correctly classified test samples.

Note: This is a simple random-search implementation for learning purposes. For more advanced experiments, Optuna or Ray Tune can automate and improve the search process.

---

## 8. Advanced Hyperparameter Tuning Using Optuna

Apart from manually implementing random search, PyTorch users can use **Optuna**, a popular hyperparameter optimization framework.

Optuna supports intelligent search techniques, including Tree-structured Parzen Estimator (TPE), which uses previous trial results to guide future experiments.

Install Optuna\:

```bash
pip install optuna
```

A simplified example of defining an Optuna objective function\:

```python
import optuna

def objective(trial):

    # Suggest hyperparameter values
    lr = trial.suggest_float(
        'learning_rate',
        0.0001,
        0.01,
        log=True
    )

    neurons = trial.suggest_categorical(
        'neurons',
        [32, 64, 128]
    )

    dropout = trial.suggest_float(
        'dropout',
        0.1,
        0.5
    )

    # Create model
    model = NeuralNetwork(
        input_size=X_train.shape[1],
        hidden_layers=2,
        neurons=neurons,
        dropout=dropout
    )

    # Prepare DataLoaders
    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=32,
        shuffle=True
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=32
    )

    # Train model
    val_loss = train_model(
        model,
        train_loader,
        val_loader,
        learning_rate=lr,
        epochs=30
    )

    return val_loss

# Create optimization study
study = optuna.create_study(
    direction='minimize'
)

# Run optimization
study.optimize(
    objective,
    n_trials=20
)

print("Best Parameters:")
print(study.best_params)

print("Best Validation Loss:")
print(study.best_value)
```

**How it works\:**

1. Optuna suggests hyperparameter values.
2. The neural network is constructed using those values.
3. The model is trained and evaluated.
4. Validation loss is returned to Optuna.
5. Optuna uses the previous trial results to suggest better configurations.
6. The process continues for the specified number of trials.

This approach is particularly useful when training deep learning models is computationally expensive.

---

## 9. Best Practices for Hyperparameter Tuning

Some important practices should be followed to achieve better results.

**1\. Start with reasonable values**

Do not experiment with extremely large or small values immediately. Start with commonly used configurations.

**2\. Tune learning rate first**

Learning rate has a significant impact on the training process. Find a suitable learning rate before extensively tuning other parameters.

**3\. Use validation data**

Always use validation data to compare different hyperparameter combinations.

**4\. Avoid overfitting**

Use dropout, regularization, and early stopping to improve generalization.

**5\. Use random search for large search spaces**

Random search is often more practical than grid search when many hyperparameters are involved.

**6\. Maintain experiment records**

Record the hyperparameters, training loss, validation loss, and accuracy of each experiment.

**7\. Use a separate test dataset**

Never repeatedly use the test dataset to select hyperparameters. Keep it for final evaluation.

**8\. Fix random seeds**

Fixing random seeds makes experiments more reproducible, although some GPU operations may still be nondeterministic.

**9\. Tune one group of parameters at a time initially**

For example, first tune learning rate, then architecture, then regularization. This makes it easier to understand the effect of each change.

## 10. Common Problems During Hyperparameter Tuning

| Problem | Explanation | Possible solution |
|--------|--------|--------|
| Overfitting | Model performs well on training data but poorly on validation data. | Dropout, L1/L2, early stopping |
| Underfitting | Model performs poorly on both training and validation data. | Increase model capacity or train longer |
| Slow convergence | Model takes too long to minimize loss. | Adjust learning rate or optimizer |
| Exploding gradients | Gradients become excessively large. | Gradient clipping and proper initialization |
| Vanishing gradients | Gradients become extremely small. | ReLU, suitable initialization, normalization |
| High computational cost | Too many configurations are being tested. | Random search, Bayesian optimization, Hyperband |

---

## 11. Difference Between Keras and PyTorch Hyperparameter Tuning

| Feature | Keras | PyTorch |
|--------|--------|--------|
| Framework | High-level deep learning API | Flexible deep learning framework |
| Built-in tuning support | Keras Tuner | No equivalent built-in tuner |
| Random search | Keras Tuner | Manual implementation or Optuna |
| Grid search | Keras Tuner | Manual implementation or external libraries |
| Bayesian optimization | Keras Tuner | Optuna and other libraries |
| Hyperband | Keras Tuner | External tuning libraries |
| Ease of implementation | Relatively easy | Requires more implementation |
| Flexibility | High | Very high |

## 12. Advantages of Hyperparameter Tuning

1. **Improves model accuracy\:** Helps identify configurations that produce better predictions.
2. **Reduces overfitting\:** Finds suitable regularization and dropout values.
3. **Improves convergence\:** Helps select appropriate learning rates and optimizers.
4. **Optimizes computational resources\:** Can reduce unnecessary training through efficient search strategies.
5. **Improves generalization\:** Helps the model perform better on previously unseen data.
6. **Improves model efficiency\:** Helps balance model complexity, training time, and predictive performance.

## 13. Conclusion

Hyperparameter tuning is an important process in deep learning that involves finding suitable values for parameters such as learning rate, batch size, number of epochs, hidden layers, neurons, dropout rate, and optimizer.

Different techniques, such as manual search, grid search, random search, Bayesian optimization, and Hyperband, can be used to find the best hyperparameter combinations.

Frameworks like Keras provide Keras Tuner, while PyTorch users can use tools such as Optuna and Ray Tune.

Proper hyperparameter tuning improves model performance, training efficiency, and generalization ability.

---

## Quick Revision: Important Points

| Term | Meaning |
|--------|--------|
| Hyperparameter tuning | Finding the best hyperparameter values |
| Grid search | Testing every specified combination |
| Random search | Testing randomly selected combinations |
| Bayesian optimization | Selecting configurations based on previous results |
| Hyperband | Eliminating poor configurations early |
| Keras Tuner | Hyperparameter tuning library for Keras |
| Optuna | Hyperparameter optimization framework |
| Validation set | Used to compare hyperparameter configurations |
| Test set | Used for final model evaluation |


---