

# Keras Functional API (`Model`\) and Non-Linear Models in Deep Learning

## 1. Introduction to Keras Functional API

The **Keras Functional API** is an advanced way of building deep learning models using Keras. It provides more flexibility than the Sequential API because it allows us to create complex neural network architectures with\:

- Multiple input layers.
- Multiple output layers.
- Branching networks.
- Shared layers.
- Residual and skip connections.
- Non-linear layer connectivity.

In a simple Sequential model, layers are connected one after another. However, in real-world deep learning applications, some architectures require layers to connect in different directions or branches.

The Functional API solves this problem by allowing developers to construct a model as a **directed acyclic graph (DAG) of layers**\.  [keras.io](https://keras.io/guides/functional_api/?utm_source=chatgpt.com) [keras.io](https://keras.io/api/models/?utm_source=chatgpt.com)

### Why is it called the Functional API?

It is called the Functional API because we define the model by specifying how data flows from the input through different layers to the output.

Instead of adding layers one after another, we call each layer on the output of another layer.

For example\:

**Basic neural network architecture**

**Input layer**

784 input features

**Dense layer**

64 neurons, ReLU

**Dense layer**

64 neurons, ReLU

**Output layer**

10 neurons, Softmax

Each layer receives the output of the previous layer, processes it, and passes the result forward.

## 2. Basic Syntax of Keras Functional API

The Functional API mainly uses three components\:

1. `Input()` – Defines the input shape of the model.
2. Layers – Defines operations performed on the input data.
3. `Model()` – Combines the input and output tensors into a complete model.

### General syntax

```python
import keras
from keras import layers

# Define the input
inputs = keras.Input(shape=(784,))

# Define hidden layers
x = layers.Dense(128, activation="relu")(inputs)
x = layers.Dense(64, activation="relu")(x)

# Define output layer
outputs = layers.Dense(10, activation="softmax")(x)

# Create model
model = keras.Model(
    inputs=inputs,
    outputs=outputs
)
```

### Explanation of each component

**A. Input layer**

```python
inputs = keras.Input(shape=(784,))
```

- Defines the shape of the input data.
- Here, each sample contains 784 features.
- The batch dimension is not specified because Keras handles it automatically.
- The resulting input shape is `(None, 784)`, where `None` represents a variable batch size.

**B. Hidden layers**

```python
x = layers.Dense(128, activation="relu")(inputs)
x = layers.Dense(64, activation="relu")(x)
```

- Creates two fully connected hidden layers.
- The first layer contains 128 neurons.
- The second layer contains 64 neurons.
- ReLU introduces non-linearity into the network.

**C. Output layer**

```python
outputs = layers.Dense(10, activation="softmax")(x)
```

- Creates an output layer with 10 neurons.
- Softmax converts the output scores into class probabilities.
- This example is suitable for a 10-class classification task.

**D. Model creation**

```python
model = keras.Model(
    inputs=inputs,
    outputs=outputs
)
```

This statement connects the input and output tensors and creates the complete Functional model.

The `Model()` class is responsible for providing training, evaluation, prediction, saving, and other model-related functionalities.  [keras.io](https://keras.io/api/models/model/?utm_source=chatgpt.com) [keras.io](https://keras.io/guides/functional_api/?utm_source=chatgpt.com)

## 3. Compiling and Training a Functional Model

After creating a model, we need to compile and train it.

### A. Compile

```python
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
```

The `compile()` method specifies\:

| Parameter | Purpose |
|--------|--------|
| Optimizer | Updates model weights to minimize loss. |
| Loss | Measures the difference between predicted and actual values. |
| Metrics | Measures model performance, such as accuracy. |

### B. Train the model

```python
history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2
)
```

- `X_train`\: Training input data.
- `y_train`\: Corresponding target labels.
- `epochs`\: Number of training iterations over the dataset.
- `batch_size`\: Number of samples processed before a weight update.
- `validation_split`\: Percentage of training data reserved for validation.

### C. Evaluate the model

```python
loss, accuracy = model.evaluate(X_test, y_test)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy)
```

### D. Make predictions

```python
predictions = model.predict(X_test)
```

### E. Display model architecture

```python
model.summary()
```

To visualize the network\:

```python
keras.utils.plot_model(
    model,
    to_file="model.png",
    show_shapes=True,
    show_layer_names=True
)
```

---

## 4. Understanding Non-Linear Models in Keras

Before studying non-linear models, we need to understand two different meanings of the word *non-linear*\.

**1\. Non-linear activation\:** A mathematical transformation such as ReLU, sigmoid, or tanh that allows a neural network to learn non-linear relationships.

**2\. Non-linear model topology\:** A neural network architecture in which layers are not connected in a simple sequential order. It can contain branches, multiple paths, shared layers, and skip connections.

In the context of the Keras Functional API, non-linear models generally refer to the second meaning: **non-linear connectivity between layers**\.  [keras.io](https://keras.io/guides/functional_api/?utm_source=chatgpt.com) [TensorFlow](https://www.tensorflow.org/guide/keras/functional_api?utm_source=chatgpt.com)

### 4.1 Sequential vs Non-linear model architecture

**A. Sequential architecture**

In a Sequential model, every layer is connected to the next layer in a straight sequence.

**Sequential model**

Characteristics\:

- Every layer has a single forward connection to the next layer.
- Data follows one path.
- Simple to design and train.
- Suitable for basic feedforward neural networks and straightforward CNNs.

**B. Non-linear topology**

In a non-linear architecture, data can flow through different branches and paths before reaching the output.

**Non-linear model**

**Input layer**

**Shared feature layer**

**Branch A**

**Dense 64**

**Branch B**

**Dense 32**

**Merge / Concatenate**

**Output layer**

Characteristics\:

- A layer can connect to multiple subsequent layers.
- Multiple paths can exist within the same network.
- Outputs from different branches can be combined.
- The architecture can contain multiple inputs and outputs.
- Useful for advanced architectures such as ResNet, Inception, and Siamese networks.

**Important\:** The term non-linear topology does not mean that the network is necessarily using non-linear activation functions. These are two separate concepts.

---

## 5. Types of Non-Linear Models in Keras

There are several important ways to create non-linear model architectures using the Functional API.

### 5.1 Branching Neural Networks

A branching neural network is an architecture where one input or shared feature representation is divided into multiple processing paths.

Each branch performs a different operation or learns a different set of features.

For example, suppose we want to predict the price of a house using its area, location, number of rooms, and age.

We can divide the input into two branches\:

- Branch A: Processes house size and room-related information.
- Branch B: Processes location and age-related information.
- Merge: Combines the learned features to predict the final house price.

**Architecture\:**

House input features

**Branch A**

Area + rooms

Dense 64

**Branch B**

Location + age

Dense 64

Concatenate features

House price prediction

**Keras implementation\:**

```python
import keras
from keras import layers

# Input layer
inputs = keras.Input(shape=(4,))

# Branch A
branch_a = layers.Dense(
    64, activation="relu"
)(inputs)

branch_a = layers.Dense(
    32, activation="relu"
)(branch_a)

# Branch B
branch_b = layers.Dense(
    64, activation="relu"
)(inputs)

branch_b = layers.Dense(
    32, activation="relu"
)(branch_b)

# Merge both branches
merged = layers.Concatenate()(
    [branch_a, branch_b]
)

# Output
outputs = layers.Dense(1)(merged)

# Create model
model = keras.Model(
    inputs=inputs,
    outputs=outputs
)

model.summary()
```

**Explanation\:**

1. `keras.Input()` defines four input features.
2. The input is passed into two separate branches.
3. Both branches independently learn different feature representations.
4. `layers.Concatenate()` combines the outputs of both branches.
5. The final Dense layer predicts the house price.

Since both branches output 32 features, concatenation produces 64 features.

**Applications\:**

- Image classification.
- Feature extraction.
- House price prediction.
- Multimodal learning.
- Medical diagnosis.

### 5.2 Multiple Input Models

A multiple-input model accepts more than one independent input source.

This is useful when a prediction requires different types of data.

For example, a movie recommendation model could accept\:

- Movie information.
- User information.
- User rating history.

These inputs are processed separately and then combined to generate a recommendation.

**Architecture\:**

**Input 1**

Movie details

**Input 2**

User profile

**Input 3**

Rating history

Concatenate all inputs

Recommendation output

**Keras implementation\:**

```python
import keras
from keras import layers

# Three separate inputs
movie_input = keras.Input(
    shape=(20,),
    name="movie_input"
)

user_input = keras.Input(
    shape=(10,),
    name="user_input"
)

rating_input = keras.Input(
    shape=(5,),
    name="rating_input"
)

# Process movie information
movie_features = layers.Dense(
    32, activation="relu"
)(movie_input)

# Process user information
user_features = layers.Dense(
    32, activation="relu"
)(user_input)

# Process rating information
rating_features = layers.Dense(
    32, activation="relu"
)(rating_input)

# Combine all features
combined = layers.Concatenate()([
    movie_features,
    user_features,
    rating_features
])

# Prediction
outputs = layers.Dense(
    1, activation="sigmoid"
)(combined)

# Create model
model = keras.Model(
    inputs=[
        movie_input,
        user_input,
        rating_input
    ],
    outputs=outputs
)
```

**Explanation\:**

- `movie_input`, `user_input`, and `rating_input` define three independent input tensors.
- Each input goes through its own Dense layer.
- `Concatenate()` combines their learned features.
- The final layer produces a prediction.

During training, data must be supplied for all three inputs in the same sample order.

For example\:

```python
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    [movie_data, user_data, rating_data],
    labels,
    epochs=10,
    batch_size=32
)
```

### 5.3 Multiple Output Models

A multiple-output model produces more than one prediction from a single model.

It is useful when a single input needs to solve multiple related prediction tasks.

For example, an image recognition model may predict\:

- Whether an image contains an animal.
- Which animal is present.
- Whether the animal is domestic or wild.

**Architecture\:**

Image input

Shared feature extraction layers

**Output 1**

Animal present?

**Output 2**

Animal type

**Output 3**

Animal category

**Keras implementation\:**

```python
import keras
from keras import layers

# Input
inputs = keras.Input(shape=(100,))

# Shared layers
x = layers.Dense(128, activation="relu")(inputs)
x = layers.Dense(64, activation="relu")(x)

# Output 1: Animal detection
animal_output = layers.Dense(
    1,
    activation="sigmoid",
    name="animal"
)(x)

# Output 2: Animal classification
type_output = layers.Dense(
    5,
    activation="softmax",
    name="animal_type"
)(x)

# Output 3: Domestic or wild
category_output = layers.Dense(
    2,
    activation="softmax",
    name="category"
)(x)

# Create model
model = keras.Model(
    inputs=inputs,
    outputs=[
        animal_output,
        type_output,
        category_output
    ]
)
```

**Compiling a multiple-output model\:**

```python
model.compile(
    optimizer="adam",

    loss={
        "animal": "binary_crossentropy",
        "animal_type": "categorical_crossentropy",
        "category": "categorical_crossentropy"
    },

    loss_weights={
        "animal": 1.0,
        "animal_type": 1.0,
        "category": 0.5
    },

    metrics={
        "animal": ["accuracy"],
        "animal_type": ["accuracy"],
        "category": ["accuracy"]
    }
)
```

Here, `loss_weights` controls how much each prediction task contributes to the total training loss.

The total loss is\:

$$
L_{total}=L_1+L_2+0.5L_3
$$

This approach is known as **multi-task learning**\.  [keras.io](https://keras.io/guides/functional_api/?utm_source=chatgpt.com) [GitHub](https://github.com/keras-team/keras-io/blob/master/guides/md/functional_api.md?utm_source=chatgpt.com)

### 5.4 Shared Layers in Functional Models

A shared layer is a layer that is used multiple times within the same model.

Instead of creating separate layers with separate weights, we reuse the same layer object for different inputs.

This means all uses of that layer share the same trainable parameters.

**Example: Siamese Neural Network**

A Siamese network compares two input samples and learns whether they are similar or different.

For example\:

- Input 1: First person's face image.
- Input 2: Second person's face image.
- Both images pass through the same feature extraction network.
- Their feature vectors are compared to calculate similarity.

Image A

Shared CNN

Image B

Same CNN

Compare feature vectors

Similarity score

**Keras implementation\:**

```python
import keras
from keras import layers

# Define a shared feature extraction network
shared_network = keras.Sequential([
    layers.Dense(128, activation="relu"),
    layers.Dense(64, activation="relu")
])

# Two inputs
input_a = keras.Input(shape=(100,))
input_b = keras.Input(shape=(100,))

# Apply the SAME network to both inputs
features_a = shared_network(input_a)
features_b = shared_network(input_b)

# Compare the extracted features
difference = layers.Lambda(
    lambda x: keras.ops.abs(x[0] - x[1])
)([features_a, features_b])

# Similarity prediction
outputs = layers.Dense(
    1, activation="sigmoid"
)(difference)

# Create model
model = keras.Model(
    inputs=[input_a, input_b],
    outputs=outputs
)
```

**Explanation\:**

1. `shared_network` defines a feature extraction network.
2. Two input tensors are created.
3. The same network is applied to both inputs.
4. Both inputs produce feature vectors of size 64.
5. The absolute difference between the feature vectors is calculated.
6. The final Dense layer generates a similarity score between 0 and 1.

The important point is that both inputs use the same network weights.

**Applications\:**

- Face recognition.
- Signature verification.
- Image similarity detection.
- Duplicate image detection.
- Text similarity.

### 5.5 Residual Networks and Skip Connections

A residual connection, also called a skip connection, allows information to bypass one or more layers and connect directly to a later layer.

This technique is widely used in deep neural networks, particularly in ResNet architectures.

In a normal neural network, information flows through every layer sequentially.

However, in a residual network, the original input can be added directly to the output of deeper layers.

**Normal network\:**

$$
x \rightarrow F(x)
$$

**Residual network\:**

$$
y=F(x)+x
$$

Where\:

- $x$ \= Original input.
- $F(x)$ \= Transformation performed by intermediate layers.
- $y$ \= Final residual output.

**Architecture\:**

Input $x$

**Dense layer**

ReLU

**Dense layer**

Feature transformation

**Skip connection**

Original input x

**Add operation**

F(x) + x

Residual output

**Keras implementation\:**

```python
import keras
from keras import layers

# Input
inputs = keras.Input(shape=(64,))

# Main path
x = layers.Dense(
    64, activation="relu"
)(inputs)

x = layers.Dense(
    64
)(x)

# Skip connection
x = layers.Add()([inputs, x])

# Activation
x = layers.Activation("relu")(x)

# Output
outputs = layers.Dense(10, activation="softmax")(x)

# Create model
model = keras.Model(
    inputs=inputs,
    outputs=outputs
)

model.summary()
```

**Explanation\:**

1. The input contains 64 features.
2. The first Dense layer transforms the input.
3. The second Dense layer performs another transformation.
4. `layers.Add()` adds the original input to the transformed output.
5. ReLU activation is applied to the combined result.
6. The final Dense layer produces the prediction.

**Important condition\:** The two tensors passed to `layers.Add()` must have compatible shapes. In this example, both have 64 features.

When the dimensions do not match, we can use a projection layer to adjust the shortcut\:

```python
shortcut = layers.Dense(128)(inputs)

x = layers.Dense(128, activation="relu")(inputs)
x = layers.Dense(128)(x)

x = layers.Add()([shortcut, x])
```

### Why are skip connections important?

Deep neural networks can suffer from the vanishing gradient problem, where gradients become extremely small as they propagate backward through many layers.

Skip connections provide an alternative gradient path, making it easier for information and gradients to pass through the network.

Important advantages include\:

- Improve gradient propagation.
- Make training deeper networks easier.
- Reduce degradation problems in very deep networks.
- Help preserve information from earlier layers.

**Applications\:**

- ResNet.
- Image classification.
- Object detection.
- Image segmentation.
- Medical image analysis.

 [keras.io](https://keras.io/guides/functional_api/?utm_source=chatgpt.com) [TensorFlow](https://www.tensorflow.org/guide/keras/functional_api?utm_source=chatgpt.com)

---

## 6. Other Important Non-Linear Architectures

The Functional API supports several advanced neural network architectures.

| Architecture | Main concept | Application |
|--------|--------|--------|
| Inception Network | Multiple convolution branches operating in parallel | Image classification |
| ResNet | Skip and residual connections | Deep image recognition |
| Siamese Network | Shared network weights for two inputs | Similarity detection |
| U-Net | Encoder-decoder structure with skip connections | Image segmentation |
| Multi-task Network | One shared feature extractor with multiple outputs | Multiple predictions |
| Autoencoder | Encoder and decoder connected as a model | Data compression and reconstruction |

These architectures use different combinations of branching, merging, shared layers, and skip connections.

## 7. Difference Between Sequential API and Functional API

| Feature | Sequential API | Functional API |
|--------|--------|--------|
| Architecture | Linear | Linear or non-linear topology |
| Input | Usually one input | Multiple inputs supported |
| Output | Usually one output | Multiple outputs supported |
| Branching | Not directly supported | Supported |
| Skip connections | Not directly supported | Supported |
| Shared layers | Limited | Supported |
| Model complexity | Simple | Simple to complex |
| Suitable for | Basic neural networks | Advanced neural networks |
| Model visualization | Supported | Supported |

The Functional API is generally preferred when the network requires complex connections between layers.

## 8. Advantages of Keras Functional API

1\. **Flexible architecture\:** Supports complex architectures with branching and multiple connections.

2\. **Multiple inputs and outputs\:** Allows different types of data to be processed together and multiple predictions to be generated.

3\. **Layer sharing\:** The same layer can be reused across different inputs, saving parameters and enforcing shared learning.

4\. **Model visualization\:** The entire architecture can be represented as a graph using `plot_model()`\.

5\. **Model reuse\:** Intermediate models and layers can be reused to construct larger architectures.

6\. **Easy debugging\:** Model input and output shapes can be inspected during model construction.

7\. **Supports advanced architectures\:** Useful for ResNet, Inception, Siamese networks, and multi-task learning.

## 9. Limitations of Keras Functional API

1. It is more complicated than Sequential API for beginners.
2. Managing several branches and connections can make the code difficult to understand.
3. Tensor shapes must be compatible when merging layers.
4. It is designed around static directed acyclic graphs.
5. Highly dynamic architectures, such as certain recursive neural networks, are not naturally represented using the Functional API.

For architectures that require more flexible control flow, Keras provides **Model Subclassing**, where developers define their own model class and implement its `call()` method.  [keras.io](https://keras.io/getting-started/functional-api-guide/?utm_source=chatgpt.com) [keras.io](https://keras.io/api/models/model/?utm_source=chatgpt.com)

## 10. Non-Linear Activation vs Non-Linear Model Topology

This is an important distinction for understanding deep learning.

### A. Non-linear activation functions

Activation functions introduce non-linearity into neural networks, allowing them to learn complex relationships.

Some commonly used activation functions are\:

| Activation | Formula | Main use |
|--------|--------|--------|
| ReLU | $f(x)=\max(0,x)$ | Hidden layers |
| Sigmoid | $f(x)=\frac{1}{1+e^{-x}}$ | Binary classification |
| Tanh | $f(x)=\tanh(x)$ | Hidden layers |
| Softmax | $f(x_i)=\frac{e^{x_i}}{\sum_j e^{x_j}}$ | Multi-class classification |

For example\:

```python
x = layers.Dense(128, activation="relu")(inputs)
```

Here, ReLU introduces a non-linear transformation.

Without a non-linear activation, stacking multiple Dense layers produces an overall affine transformation, which limits the network's ability to learn complex non-linear relationships.

### B. Non-linear model topology

Non-linear topology refers to how layers are connected.

For example\:

```python
inputs = keras.Input(shape=(64,))

# Two separate branches
a = layers.Dense(32, activation="relu")(inputs)
b = layers.Dense(32, activation="relu")(inputs)

# Merge branches
x = layers.Concatenate()([a, b])

outputs = layers.Dense(10, activation="softmax")(x)

model = keras.Model(inputs, outputs)
```

Here, the architecture is non-linear in connectivity because the input branches into two different processing paths before merging.

**Remember\:**

- ReLU, sigmoid and tanh introduce mathematical non-linearity.
- Branching, merging, shared layers and skip connections introduce non-linear model topology.
- The Keras Functional API supports both.

---

## 11. Functional API vs Model Subclassing

Keras provides three major approaches to creating models: Sequential API, Functional API, and Model Subclassing.

| Feature | Sequential | Functional | Subclassing |
|--------|--------|--------|--------|
| Simple architectures | Yes | Yes | Yes |
| Multiple inputs | Limited | Yes | Yes |
| Multiple outputs | Limited | Yes | Yes |
| Branching | No direct support | Yes | Yes |
| Custom execution logic | Limited | Limited | Yes |
| Dynamic architectures | No | No | Yes |
| Ease of use | Very easy | Moderate | Advanced |

**Model subclassing example\:**

```python
import keras
from keras import layers

class MyModel(keras.Model):

    def __init__(self):
        super().__init__()

        self.dense1 = layers.Dense(
            128, activation="relu"
        )

        self.dense2 = layers.Dense(
            64, activation="relu"
        )

        self.output_layer = layers.Dense(
            10, activation="softmax"
        )

    def call(self, inputs):
        x = self.dense1(inputs)
        x = self.dense2(x)

        return self.output_layer(x)

model = MyModel()
```

In this approach\:

- `keras.Model` is inherited to create a custom model.
- `__init__()` defines the layers.
- `call()` defines how input data flows through the layers.
- The model is initialized by creating an object of the custom class.

Subclassing provides greater flexibility when the architecture requires custom operations or dynamic execution logic.  [keras.io](https://keras.io/getting-started/functional-api-guide/?utm_source=chatgpt.com) [keras.io](https://keras.io/api/models/model/?utm_source=chatgpt.com)

---

## 12. Summary: Important Keras Functional API Concepts

| Concept | Keras function/class | Purpose |
|--------|--------|--------|
| Input definition | `keras.Input()` | Defines model input |
| Model creation | `keras.Model()` | Creates the Functional model |
| Dense layer | `layers.Dense()` | Fully connected layer |
| Branch merging | `layers.Concatenate()` | Combines multiple tensors |
| Element-wise addition | `layers.Add()` | Adds tensors |
| Layer reuse | Calling the same layer again | Shares weights |
| Model compilation | `model.compile()` | Configures training |
| Model training | `model.fit()` | Trains the network |
| Model evaluation | `model.evaluate()` | Evaluates performance |
| Prediction | `model.predict()` | Generates predictions |
| Model inspection | `model.summary()` | Displays architecture |

### Conclusion

The Keras Functional API is a flexible approach for developing deep learning architectures. Unlike the Sequential API, which follows a straight layer-by-layer structure, the Functional API supports complex network connectivity through multiple inputs, multiple outputs, branching, shared layers, and residual connections.

It is particularly useful for developing advanced architectures such as ResNet, Inception, U-Net, Siamese networks, and multi-task learning models.

**Official documentation for further study\:**

- [Keras Functional API Guide](https://keras.io/guides/functional_api/?utm_source=chatgpt.com)
- [Keras Model Class Documentation](https://keras.io/api/models/model/?utm_source=chatgpt.com)
- [Keras Models API](https://keras.io/api/models/?utm_source=chatgpt.com)

---
Powered by [AI Exporter](https://saveai.net)