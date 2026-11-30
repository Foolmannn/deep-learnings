# Convolutional Neural Network (CNN) in Deep Learning

## 1. Introduction to CNN

A **Convolutional Neural Network (CNN)** is a type of Deep Neural Network (DNN) primarily designed to process data that has a grid-like structure, especially images.

CNNs are widely used in\:

- Image classification
- Object detection
- Face recognition
- Medical image analysis
- Handwriting recognition
- Video analysis
- Autonomous vehicles
- Image segmentation

A traditional Artificial Neural Network (ANN) can process image data, but it has some limitations when dealing with large images. CNNs overcome these limitations by automatically learning spatial features such as edges, corners, textures, shapes, and objects.

**Example\:**

Suppose we want to build a model that identifies whether an image contains a cat or a dog.

A CNN learns features progressively\:

1. Initial layers detect simple edges and lines.
2. Middle layers detect textures, curves, and patterns.
3. Deeper layers detect complex shapes such as eyes, ears, and faces.
4. Final layers classify the image as a cat or dog.

Unlike traditional machine learning, CNNs automatically learn relevant features instead of requiring us to manually extract them.

---

## 2. Why do we need CNN?

Before CNNs, image classification was commonly performed using traditional machine learning algorithms and fully connected neural networks.

Consider an RGB image of size\:

$$
224 \times 224 \times 3
$$

The total number of input features is\:

$$
224 \times 224 \times 3 = 150,528
$$

If we connect these inputs to 1,000 neurons in a fully connected layer\:

$$
150,528 \times 1,000 = 150,528,000
$$

This requires approximately 150 million weights, excluding biases.

This creates several problems\:

1. **High computational cost\:** A large number of parameters requires more memory and computation.
2. **Loss of spatial information\:** Flattening an image into a one-dimensional vector loses its explicit 2D spatial arrangement.
3. **Overfitting\:** A large number of parameters can cause the model to memorize training data.
4. **Poor feature extraction\:** Traditional ANNs do not naturally exploit local spatial patterns in images.

### How CNN solves these problems

CNN uses three important ideas\:

- **Local connectivity\:** Each neuron processes only a small region of the input.
- **Weight sharing\:** The same filter is applied across different image locations.
- **Hierarchical feature learning\:** Different layers learn increasingly complex features.

---

## 3. Architecture of CNN

A typical CNN consists of several layers arranged sequentially.

The main components are\:

1. Input Layer
2. Convolutional Layer
3. Activation Function (ReLU)
4. Pooling Layer
5. Flattening Layer
6. Fully Connected Layer
7. Output Layer

Let's understand each component in detail.

## 4. Input Layer

The input layer receives the image that will be processed by the CNN.

An image is represented as a multidimensional array (tensor).

There are two common types of images\:

**A. Grayscale image**

A grayscale image has only one channel.

For example\:

$$
28 \times 28 \times 1
$$

Here\:

- 28 = Height
- 28 = Width
- 1 = Number of channels

**B. RGB image**

An RGB image contains three color channels\:

- Red
- Green
- Blue

For example\:

$$
224 \times 224 \times 3
$$

Each pixel has three values representing its RGB color intensities.

The pixel values are generally between 0 and 255. Before training, they are often normalized to a range of 0 to 1\:

$$
X_{normalized}=\frac{X}{255}
$$

This helps make training more stable.

---

## 5. Convolutional Layer

(Most important CNN component)

The convolutional layer is the core component of a CNN.

It extracts important features from input images using small matrices called **filters or kernels**\.

A filter slides across the input image and performs mathematical operations to identify specific patterns.

For example\:

- Some filters detect horizontal edges.
- Some detect vertical edges.
- Some detect diagonal edges.
- Some detect curves and textures.

### 5.1 What is a filter/kernel?

A filter (kernel) is a small matrix containing learnable weights.

Common filter sizes include\:

- 3 × 3
- 5 × 5
- 7 × 7

Consider the following 3 × 3 filter\:

$$
K=
\begin{bmatrix}
1&0&-1\\
1&0&-1\\
1&0&-1
\end{bmatrix}
$$

This particular filter can respond strongly to certain vertical edges.

Suppose the input image contains the following 3 × 3 region\:

$$
I=
\begin{bmatrix}
1&2&3\\
4&5&6\\
7&8&9
\end{bmatrix}
$$

The convolution operation (more precisely, cross-correlation in most deep learning libraries) multiplies corresponding elements and adds the results.

$$
Output=\sum(I \times K)
$$

$$
=(1\times1)+(2\times0)+(3\times-1)
$$

$$
+(4\times1)+(5\times0)+(6\times-1)
$$

$$
+(7\times1)+(8\times0)+(9\times-1)
$$

$$
= -6
$$

Therefore, the output value is -6.

The same operation is repeated as the filter moves across the entire image.

### 5.2 How convolution works

The process involves\:

1. Take a small region of the input image.
2. Apply the filter to that region.
3. Multiply corresponding values.
4. Add all multiplication results.
5. Move the filter to the next position.
6. Repeat until the entire image is processed.

The resulting matrix is called a **Feature Map** or **Activation Map**\.

### 5.3 Feature Maps

A feature map represents the response of a particular filter at different locations in the image.

For example, if we apply three different filters\:

- Filter 1: Detects vertical edges.
- Filter 2: Detects horizontal edges.
- Filter 3: Detects diagonal edges.

We obtain three different feature maps.

Each filter learns to detect different features during training.

**Important\:** CNN does not usually require us to manually design these filters. Their weights are learned automatically through backpropagation and optimization algorithms such as SGD or Adam.

### 5.4 Multiple filters

A convolutional layer generally contains multiple filters.

Suppose\:

- Input image = 32 × 32 × 3
- Filter size = 3 × 3
- Number of filters = 64
- Stride = 1
- Padding = 1

Each filter has dimensions\:

$$
3\times3\times3
$$

Because the input has three channels, each filter extends through all three channels.

Each filter produces one feature map.

Therefore, 64 filters produce\:

$$
32\times32\times64
$$

The depth of the output is equal to the number of filters.

---

## 6. Important Hyperparameters of Convolutional Layers

There are several important parameters that control convolution operations.

### 6.1 Filter Size (Kernel Size)

Filter size determines the size of the region examined by a filter.

Examples\:

| Filter | Purpose |
|--------|--------|
| 3 × 3 | Detecting local patterns and features |
| 5 × 5 | Examining a larger region |
| 7 × 7 | Capturing broader patterns |

A smaller filter generally requires fewer parameters and allows more layers to be stacked.

### 6.2 Stride

Stride determines how many pixels the filter moves at each step.

Suppose a 3 × 3 filter is applied to an image.

- Stride = 1: Moves one pixel at a time.
- Stride = 2: Moves two pixels at a time.
- Stride = 3: Moves three pixels at a time.

A larger stride reduces the spatial dimensions of the output feature map.

### 6.3 Padding

Padding refers to adding extra pixels around the boundary of an input image, usually with zeros.

It helps control the output dimensions and prevents the convolution operation from shrinking the image too quickly.

There are two commonly used padding types.

**A. Valid Padding**

- No extra pixels are added.
- The filter operates only where it completely fits inside the input.
- Output dimensions become smaller.

**B. Same Padding**

- Padding is added around the image.
- For stride 1, it generally preserves the height and width.
- Boundary information is better retained.

### 6.4 Output Size Formula

The output size of a convolution operation can be calculated using\:

$$
O=\left\lfloor\frac{W-F+2P}{S}\right\rfloor+1
$$

Where\:

- $O$ \= Output size
- $W$ \= Input size
- $F$ \= Filter size
- $P$ \= Padding
- $S$ \= Stride

For height and width, this formula is applied independently.

**Example\:**

Given\:

- Input size = 32 × 32
- Filter size = 3 × 3
- Padding = 0
- Stride = 1

$$
O=\frac{32-3+2(0)}{1}+1
$$

$$
O=30
$$

Therefore, output size is\:

$$
30\times30
$$

Now consider same padding with padding = 1\:

$$
O=\frac{32-3+2(1)}{1}+1
$$

$$
O=32
$$

Therefore\:

$$
32\times32
$$

The output retains the original spatial dimensions.

For more details, see the Stanford CS231n convolutional networks notes\.  [Convolutional Neural Networks Cheatsheet](https://web.stanford.edu/~shervine/teaching/cs-230/cheatsheet-convolutional-neural-networks/?utm_source=chatgpt.com) [cs231n.github.io](https://cs231n.github.io/convolutional-networks/?utm_source=chatgpt.com)

---

## 7. Activation Function (ReLU)

After convolution, an activation function is generally applied to introduce non-linearity into the network.

The most commonly used activation function in CNN hidden layers is **ReLU (Rectified Linear Unit)**\.

Its mathematical representation is\:

$$
f(x)=\max(0,x)
$$

It works as follows\:

- If input is positive, it returns the same value.
- If input is negative, it returns zero.

Example\:

| Input | ReLU output |
|--------|--------|
| \-5 | 0 |
| \-2 | 0 |
| 0 | 0 |
| 3 | 3 |
| 8 | 8 |

### Why is ReLU used in CNN?

1. Introduces non-linearity.
2. Helps neural networks learn complex patterns.
3. Is computationally inexpensive.
4. Helps reduce the vanishing gradient problem compared with sigmoid and tanh in many settings.
5. Produces sparse activations because negative values become zero.

### Other activation functions

| Activation | Common application |
|--------|--------|
| ReLU | Hidden convolutional layers |
| Leaky ReLU | Alternative to ReLU |
| ELU | Hidden layers |
| Sigmoid | Binary classification output |
| Softmax | Multiclass classification output |

**Note\:** ReLU can suffer from the dying ReLU problem, where some neurons stop activating because their outputs remain zero.

---

## 8. Pooling Layer

(Downsampling operation)

The pooling layer reduces the spatial dimensions of feature maps while attempting to preserve important information.

It is generally applied after convolution and activation.

For example\:

Suppose the input feature map is\:

$$
4\times4
$$

After applying 2 × 2 pooling with stride 2, the output becomes\:

$$
2\times2
$$

### Why do we need pooling?

1. Reduces spatial dimensions.
2. Reduces computational requirements in subsequent layers.
3. Helps make feature representations less sensitive to small spatial shifts.
4. Can help reduce overfitting by reducing the amount of information passed forward.

There are two major types of pooling.

### 8.1 Max Pooling

Max pooling selects the maximum value from a particular region.

Consider this 4 × 4 matrix\:

$$
X=
\begin{bmatrix}
1&3&2&4\\
5&6&1&2\\
7&2&8&4\\
3&4&6&9
\end{bmatrix}
$$

Apply a 2 × 2 max pooling operation with stride 2.

Divide the matrix into four regions\:

$$
\begin{bmatrix}
1&3\\
5&6
\end{bmatrix}
\quad
\begin{bmatrix}
2&4\\
1&2
\end{bmatrix}
$$

$$
\begin{bmatrix}
7&2\\
3&4
\end{bmatrix}
\quad
\begin{bmatrix}
8&4\\
6&9
\end{bmatrix}
$$

Take the maximum value from each region\:

$$
\begin{bmatrix}
6&4\\
7&9
\end{bmatrix}
$$

**Advantages\:**

- Preserves the strongest activation in each region.
- Reduces feature map dimensions.
- Computationally inexpensive.

### 8.2 Average Pooling

Average pooling calculates the average of all values within a particular region.

Using the same input\:

$$
\begin{bmatrix}
1&3\\
5&6
\end{bmatrix}
$$

The average is\:

$$
\frac{1+3+5+6}{4}=3.75
$$

Similarly, the other regions are averaged.

The output becomes\:

$$
\begin{bmatrix}
3.75&2.25\\
4&6.75
\end{bmatrix}
$$

### Difference between Max Pooling and Average Pooling

| Max Pooling | Average Pooling |
|--------|--------|
| Selects maximum value | Calculates average value |
| Preserves strongest activations | Preserves average regional information |
| Commonly used in CNN architectures | Often used for feature aggregation |
| Highlights prominent features | Smooths feature representations |

### 8.3 Global Average Pooling

Global Average Pooling (GAP) calculates the average of every spatial feature map.

For example, if the input is\:

$$
7\times7\times512
$$

Global average pooling calculates one average value for each of the 512 channels.

The output becomes\:

$$
1\times1\times512
$$

It is often used instead of flattening and large fully connected layers to reduce the number of parameters.

---

## 9. Flattening Layer

After convolution and pooling operations, the CNN produces multidimensional feature maps.

However, a traditional fully connected layer expects a one-dimensional input vector.

The flattening layer converts the multidimensional feature maps into a one-dimensional vector.

Example\:

Suppose the feature map dimensions are\:

$$
7\times7\times64
$$

Total elements\:

$$
7\times7\times64=3136
$$

After flattening\:

$$
3136\times1
$$

**Important\:** Flattening does not perform feature extraction or learn weights. It simply reshapes the data.

---

## 10. Fully Connected Layer

A fully connected layer (Dense layer) connects every neuron to every neuron in the next layer.

It is generally used toward the end of a traditional CNN architecture.

Its main purpose is to combine the extracted features and learn relationships between them for classification.

For example, in a cat-versus-dog classification problem, the fully connected layer combines features such as\:

- Ear shape
- Eye shape
- Face structure
- Fur patterns

It then learns how these features contribute to the final prediction.

The output of a fully connected layer is calculated as\:

$$
Y=f(WX+b)
$$

Where\:

- $X$ \= Input vector
- $W$ \= Weight matrix
- $b$ \= Bias
- $f$ \= Activation function

---

## 11. Output Layer

The output layer generates the final prediction of the CNN.

The activation function depends on the type of classification problem.

### A. Binary Classification

Example: Cat vs Dog.

One output neuron can be used with a sigmoid activation function.

$$
\sigma(x)=\frac{1}{1+e^{-x}}
$$

Output range\:

$$
0\leq y\leq1
$$

For example\:

- 0.90 = 90% predicted probability of class 1.
- 0.10 = 10% predicted probability of class 1.

### B. Multiclass Classification

Example: Classifying an image into\:

- Cat
- Dog
- Horse
- Bird

A Softmax activation function is generally used.

$$
Softmax(z_i)=
\frac{e^{z_i}}{\sum_{j=1}^{n}e^{z_j}}
$$

It converts output scores into a probability distribution.

Example\:

| Class | Predicted probability |
|--------|--------|
| Cat | 0.75 |
| Dog | 0.15 |
| Horse | 0.05 |
| Bird | 0.05 |

The model predicts Cat because it has the highest probability.

---

## 12. Complete Working Process of CNN

Let's understand the complete workflow using a cat-and-dog image classification example.

| Step | Layer | Operation |
|--------|--------|--------|
| 1 | Input | Receives image |
| 2 | Convolution | Extracts features |
| 3 | ReLU | Introduces non-linearity |
| 4 | Pooling | Reduces dimensions |
| 5 | Convolution | Extracts complex features |
| 6 | ReLU | Introduces non-linearity |
| 7 | Pooling | Further reduces dimensions |
| 8 | Flatten | Converts feature maps into vector |
| 9 | Fully Connected | Combines learned features |
| 10 | Output | Predicts the class |

The entire process can be summarized as\:

$$
Input \rightarrow Conv \rightarrow ReLU
$$

$$
\rightarrow Pool \rightarrow Conv \rightarrow ReLU
$$

$$
\rightarrow Pool \rightarrow Flatten
$$

$$
\rightarrow Dense \rightarrow Output
$$

This is a typical CNN architecture. Modern CNNs may use residual connections, normalization, global average pooling, and other components.

---

# 13. How CNN Learns: Training Process

One of the most important concepts in CNN is understanding how the network learns filters automatically.

Initially, the filters contain randomly initialized weights. During training, the CNN adjusts these weights to minimize prediction errors.

The training process involves the following steps.

### Step 1: Forward Propagation

An image is passed through the CNN.

The network performs\:

- Convolution
- Activation
- Pooling
- Classification

Finally, it generates a prediction.

Example\:

Actual class: Dog

Predicted class: Cat

### Step 2: Calculate Loss

The loss function measures the difference between the actual output and predicted output.

For multiclass classification, categorical cross-entropy is commonly used.

$$
L=-\sum_{i=1}^{C}y_i\log(\hat y_i)
$$

Where\:

- $C$ \= Number of classes
- $y_i$ \= Actual label
- $\hat y_i$ \= Predicted probability

A higher loss generally indicates a worse prediction.

### Step 3: Backpropagation

Backpropagation calculates gradients of the loss with respect to the network's trainable parameters.

These gradients indicate how the filters, biases, and dense-layer weights should change to reduce the loss.

Importantly, convolutional filters are also updated during backpropagation.

### Step 4: Weight Update

An optimizer updates the model parameters.

For example, using Gradient Descent\:

$$
W_{new}=W_{old}-\alpha\frac{\partial L}{\partial W}
$$

Where\:

- $W$ \= Model weights
- $\alpha$ \= Learning rate
- $L$ \= Loss function

### Step 5: Repeat

The process repeats over multiple batches and epochs.

Gradually, the CNN learns useful filters and improves its classification performance.

**Important connection with your previous Deep Learning topics\:**

CNN uses the same fundamental optimization concepts you have studied\:

- Gradient Descent
- Backpropagation
- Momentum
- RMSprop
- Adam
- Learning Rate Scheduling
- Weight Initialization
- Regularization

The main difference is that CNN uses convolutional layers to learn spatial features.

---

# 14. Implementation of CNN using Python

Let's implement a CNN for handwritten digit classification using the MNIST dataset.

The MNIST dataset contains 70,000 grayscale images of handwritten digits from 0 to 9.

Each image has dimensions\:

$$
28\times28\times1
$$

We will use\:

- TensorFlow/Keras
- PyTorch

## A. CNN using TensorFlow/Keras

### Step 1: Import Libraries

```python
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

print(tf.__version__)
```

### Step 2: Load MNIST Dataset

```python
(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.mnist.load_data()
)

print("Training:", x_train.shape)
print("Testing:", x_test.shape)
```

Output\:

```text
Training: (60000, 28, 28)
Testing: (10000, 28, 28)
```

### Step 3: Preprocess the Dataset

Normalize pixel values between 0 and 1 and add the channel dimension.

```python
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Add channel dimension
x_train = x_train[..., None]
x_test = x_test[..., None]

print(x_train.shape)
```

Output\:

```text
(60000, 28, 28, 1)
```

### Step 4: Build CNN Model

```python
model = models.Sequential([

    # Input layer
    layers.Input(shape=(28, 28, 1)),

    # First convolution block
    layers.Conv2D(
        32,
        kernel_size=(3, 3),
        activation='relu',
        padding='same'
    ),

    layers.MaxPooling2D(pool_size=(2, 2)),

    # Second convolution block
    layers.Conv2D(
        64,
        kernel_size=(3, 3),
        activation='relu',
        padding='same'
    ),

    layers.MaxPooling2D(pool_size=(2, 2)),

    # Flatten
    layers.Flatten(),

    # Fully connected layer
    layers.Dense(128, activation='relu'),

    # Output layer
    layers.Dense(10, activation='softmax')
])
```

### Step 5: Compile the Model

```python
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
```

**Explanation\:**

- `Conv2D(32)`\: Learns 32 different filters.
- `kernel_size=(3,3)`\: Uses 3 × 3 filters.
- `activation='relu'`\: Applies ReLU.
- `MaxPooling2D`\: Reduces spatial dimensions.
- `Flatten`\: Converts feature maps into a vector.
- `Dense(128)`\: Learns combinations of extracted features.
- `Dense(10)`\: Produces probabilities for 10 classes.
- `softmax`\: Produces multiclass probabilities.

### Step 6: Train the Model

```python
history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.2
)
```

### Step 7: Evaluate the Model

```python
test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test
)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)
```

### Step 8: Make Predictions

```python
predictions = model.predict(x_test[:5])

for i in range(5):
    predicted_class = predictions[i].argmax()

    print(
        "Predicted:", predicted_class,
        "Actual:", y_test[i]
    )
```

### Step 9: Plot Training Accuracy

```python
plt.plot(history.history['accuracy'],
         label='Training Accuracy')

plt.plot(history.history['val_accuracy'],
         label='Validation Accuracy')

plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('CNN Training Performance')

plt.legend()
plt.show()
```

---

## B. CNN using PyTorch

Now let's implement the same type of CNN using PyTorch.

### Step 1: Import Libraries

```python
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
```

### Step 2: Load Dataset

```python
transform = transforms.Compose([
    transforms.ToTensor()
])

train_dataset = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.MNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)
```

`ToTensor()` converts image values into tensors and scales the pixel values to the range 0–1.

### Step 3: Define CNN Architecture

```python
class CNN(nn.Module):

    def __init__(self):
        super(CNN, self).__init__()

        self.conv1 = nn.Conv2d(
            1, 32, kernel_size=3, padding=1
        )

        self.pool = nn.MaxPool2d(
            kernel_size=2, stride=2
        )

        self.conv2 = nn.Conv2d(
            32, 64, kernel_size=3, padding=1
        )

        self.fc1 = nn.Linear(64 * 7 * 7, 128)

        self.fc2 = nn.Linear(128, 10)

        self.relu = nn.ReLU()

    def forward(self, x):

        x = self.relu(self.conv1(x))
        x = self.pool(x)

        x = self.relu(self.conv2(x))
        x = self.pool(x)

        x = torch.flatten(x, 1)

        x = self.relu(self.fc1(x))

        x = self.fc2(x)

        return x

model = CNN()

print(model)
```

Notice that PyTorch's `CrossEntropyLoss` expects raw logits, so we do not apply Softmax inside the model.

### Step 4: Define Loss and Optimizer

```python
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)
```

### Step 5: Train the CNN

```python
epochs = 10

for epoch in range(epochs):

    model.train()

    running_loss = 0.0

    for images, labels in train_loader:

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update weights
        optimizer.step()

        running_loss += loss.item()

    print(
        f"Epoch [{epoch+1}/{epochs}], "
        f"Loss: {running_loss/len(train_loader):.4f}"
    )
```

### Step 6: Evaluate the Model

```python
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print("Test Accuracy:", accuracy, "%")
```

### Important: Keras vs PyTorch

| Keras | PyTorch |
|--------|--------|
| `Conv2D()` | `nn.Conv2d()` |
| `MaxPooling2D()` | `nn.MaxPool2d()` |
| `Flatten()` | `torch.flatten()` |
| `Dense()` | `nn.Linear()` |
| `model.compile()` | Manually define loss and optimizer |
| `model.fit()` | Manual training loop |
| `model.evaluate()` | Manual evaluation loop |

---

# 15. Popular CNN Architectures

Several CNN architectures have been developed to improve image recognition performance.

**1\. LeNet-5 (1998)**

- One of the earliest successful CNN architectures.
- Developed for handwritten digit recognition.
- Uses convolution, subsampling, and fully connected layers.

---

**2\. AlexNet (2012)**

- Won the ImageNet Large Scale Visual Recognition Challenge in 2012.
- Used ReLU, dropout, and GPU training.
- Helped popularize deep CNNs.

---

**3\. VGGNet (2014)**

- Uses multiple small 3 × 3 convolution filters.
- Has architectures such as VGG16 and VGG19.
- Known for its simple and uniform architecture.

---

**4\. GoogLeNet / Inception (2014)**

- Uses Inception modules.
- Applies multiple filter sizes in parallel.
- Uses 1 × 1 convolutions to reduce computational cost.

---

**5\. ResNet (2015)**

- Introduces residual connections (skip connections).
- Helps train very deep neural networks.
- Addresses degradation problems associated with increasing network depth.

---

**6\. MobileNet (2017)**

- Designed for mobile and resource-constrained devices.
- Uses depthwise separable convolutions.
- Reduces computational requirements and model size.

---

# 16. Advantages of CNN

1\. **Automatic feature extraction\:** CNN automatically learns important image features without manual feature engineering.

2\. **Parameter sharing\:** The same filter weights are reused across different image locations, reducing the number of parameters.

3\. **Spatial feature learning\:** CNN understands local spatial relationships between pixels.

4\. **Translation tolerance\:** Convolution and pooling can help recognize features even when their positions change slightly.

5\. **Hierarchical learning\:** It learns simple features in initial layers and complex features in deeper layers.

6\. **High accuracy\:** CNNs have achieved excellent results in many computer vision tasks.

7\. **End-to-end learning\:** Feature extraction and classification can be trained together.

# 17. Disadvantages of CNN

1\. **High computational requirements\:** Deep CNNs can require powerful GPUs and substantial memory.

2\. **Large training datasets\:** Complex CNNs generally need large amounts of labeled data to generalize well.

3\. **Training time\:** Training deep architectures can take considerable time.

4\. **Black-box nature\:** Understanding exactly why a CNN makes a particular prediction can be difficult.

5\. **Overfitting\:** CNNs can memorize training examples, particularly when datasets are small.

6\. **Sensitivity to image variations\:** Significant rotations, changes in scale, lighting, or viewpoint can affect predictions unless the model is trained to handle them.

7\. **Hyperparameter selection\:** Selecting appropriate filter sizes, number of layers, learning rates, and other parameters can be challenging.

---

# 18. Applications of CNN

**Medical imaging**

Detecting abnormalities in X-rays, CT scans, and MRI images.

**Self-driving vehicles**

Detecting vehicles, pedestrians, traffic signs, and road boundaries.

**Face recognition**

Detecting and recognizing faces.

**Agriculture**

Identifying plant diseases and crop conditions.

**Industrial inspection**

Detecting defects in manufactured products.

**Remote sensing**

Land-use classification, satellite image analysis, and environmental monitoring.

---

# 19. Types of CNN

CNNs can be classified according to the dimensionality of the input data.

| Type | Input | Applications |
|--------|--------|--------|
| 1D CNN | One-dimensional signals | Audio, time-series, sensor data |
| 2D CNN | Two-dimensional images | Image classification, object detection |
| 3D CNN | Three-dimensional volumes | Medical imaging, video analysis |

### 1D CNN

Processes sequential data using one-dimensional convolution filters.

Examples\:

- Speech recognition
- ECG signal classification
- Time-series forecasting

### 2D CNN

Processes images using two-dimensional filters.

Examples\:

- Face recognition
- Image classification
- Object detection

### 3D CNN

Uses three-dimensional filters to extract spatial and temporal features.

Examples\:

- Video classification
- Brain MRI analysis
- 3D medical image segmentation

---

# 20. Techniques to Improve CNN Performance

Several techniques can improve CNN accuracy and generalization.

| Technique | Purpose |
|--------|--------|
| Data Augmentation | Creates modified training images |
| Dropout | Reduces overfitting |
| Batch Normalization | Stabilizes and often accelerates training |
| Transfer Learning | Reuses pretrained CNN models |
| Learning Rate Scheduling | Adjusts learning rate during training |
| L2 Regularization | Penalizes excessively large weights |
| Early Stopping | Stops training when validation performance stops improving |

### Data Augmentation

Data augmentation artificially increases training data diversity through transformations such as\:

- Rotation
- Flipping
- Zooming
- Cropping
- Brightness adjustment

### Transfer Learning

Transfer learning uses a CNN pretrained on a large dataset and adapts it to another task.

For example, we can use pretrained models such as\:

- VGG16
- ResNet50
- MobileNetV2
- EfficientNet

Instead of training an entire CNN from scratch, we can reuse its previously learned features.

This is particularly useful when the available dataset is small.

---

# 21. CNN vs Traditional ANN

| Feature | ANN | CNN |
|--------|--------|--------|
| Architecture | Fully connected layers | Convolutional and other layers |
| Feature extraction | Often requires manual feature extraction | Automatic feature extraction |
| Spatial information | Not naturally preserved after flattening | Naturally captures spatial patterns |
| Parameters | Often very large for images | Reduced through weight sharing |
| Image processing | Less suitable for large images | Particularly suitable |
| Weight sharing | Generally no | Yes |
| Main applications | Tabular data, general prediction | Images, videos, spatial data |

# 22. Important CNN Terminologies

| Terminology | Meaning |
|--------|--------|
| Kernel / Filter | Small matrix used to extract features |
| Feature Map | Output generated by a convolution filter |
| Stride | Number of pixels the filter moves |
| Padding | Extra pixels added around image boundaries |
| Pooling | Operation used to reduce spatial dimensions |
| Receptive Field | Input region that influences a particular neuron |
| Channels | Depth dimension of image or feature maps |
| Flattening | Conversion of multidimensional data into a vector |
| Weight Sharing | Reusing the same filter weights across locations |
| Downsampling | Reducing spatial resolution |
| Global Average Pooling | Averaging each entire feature map |

---

# 23. Important Points to Remember

1. CNN stands for Convolutional Neural Network.
2. CNN is primarily used for image and spatial data processing.
3. The convolutional layer is responsible for automatic feature extraction.
4. Filters or kernels detect different patterns in images.
5. ReLU introduces non-linearity.
6. Pooling reduces the spatial dimensions of feature maps.
7. Flattening converts feature maps into a one-dimensional vector.
8. Fully connected layers perform final feature combination and classification.
9. Sigmoid is commonly used for binary classification.
10. Softmax is commonly used for multiclass classification.
11. CNN learns filter weights through backpropagation.
12. Adam and SGD are commonly used optimizers for training CNNs.

## 24. Recommended Learning Resources

These are useful resources for understanding CNN mathematically and visually\:

1. Stanford CS231n – Convolutional Neural Networks — Detailed explanation of convolution, pooling, filters, and CNN architecture.
2. Stanford CS230 – CNN Cheatsheet — Useful formulas and architecture summaries.
3. Stanford CNN Lecture — Video lecture explaining convolutional networks.
4. University of Washington – CNN with PyTorch — Practical CNN implementation.

---

## 25. Practice Questions

Use these questions to check your understanding.

![PyImageSearch Gurus: Computer Vision and OpenCV Course](https://images.openai.com/static-rsc-4/IwerLeFkaAFf-ck8IghOHggQdTuKK8GgjAOj0dMLS7EsFKxc3h_No_HImuJQ5R8D3JODdwHRUsgsKf0PYn0Ma9SqWbUWdZ4QSx661EhCXHN1BpcTl4qLtqn3GfUwhvvYOzn403VtJXFPeuN6PHqbnohXcX0jQZej9Wjg9PEpg_CDYtByal3de-nHE_DV2oNP?purpose=fullsize)

![1) Visualizing the layers of DNN - 한땀한땀 딥러닝 컴퓨터 비전 백과사전](https://images.openai.com/static-rsc-4/tTRQf7WzOEAWAg1ROfJ6uu4cl7blE9uIKM5c3w5jcy0QMBjWRBCfJp5S6zVmO0-FxIysHAL_A2hRYnNg-YnpHg8GSFj3J97iMmuCbDobWVwJL2qHSazu6yN09In_D5PTd_mDWoRPT1h75HVe5YQcWp1ZnYOXA02cHvHzOxX8etYBM7gJzIjjrpvfFVB3b4n-?purpose=fullsize)

![Checking your browser - reCAPTCHA](https://images.openai.com/static-rsc-4/QBiVIqmdjBQC_I1ghbNtTLcP3B89fO5U49sGMCkUqoXZyUPhLqpghb81yrBWRCWdCLcZkkTENIFK-C0WHO5o3CRbGUUNOU6zRN-Rko3HwzDb_zq5tNMsdvWw6yejGGGCOpLra6ugNpcxwIBf8vaEtdoGxN7G3ZM6yF0nEuGYoNvUjwUuwrYfMA6wKpGzSB7U?purpose=fullsize)

![Scientific Machine Learning – SciML](https://images.openai.com/static-rsc-4/3U57ZlAywRYvOWknwJjcMu8ONW6YT2zLmGYx1hSfn8EVCNOrqxWx3KTcfgq9AdsKOCVIevbyL2r65neG29YkbZBHgX_8v142tTtKJDzhocp-rbKsssT4ZEqVrtjIAERzLXKo799l5dt8v8SuiKH1P0EnN5Tvm-tLHpjEvJvskTFBforrcqVRwf5sC7phYYqA?purpose=fullsize)

![Convolutional neural networks.](https://images.openai.com/static-rsc-4/h5cMASFvVmxnUJw2QAfieARRtH_WGSw3tJZXLHWZ67wwnktfa6z1ssTRNZlGcXbn56K1kqRECjGvd2-SHVq2EzSdy1pAaDQTjPvUE1Hbh57D2KyPyxChpu2vL29DryHvPwg0YIZRW1EW_RWsRpPFDjRJU6Wz6pzCZEXdPsygKCdtLto8xjyQ_Hya0tzW7lho?purpose=fullsize)

![Convolutional Neural Networks and Image Embeddings](https://images.openai.com/static-rsc-4/IbKm3HSEwugR9AoUjoVBIDSHL1MjQlwo3YkmN1haxfQcQeU6xsnppoa0UrE1NSPSx3vdQWNDiY-aUgcVerb7E095rANM1sXcSbD__ebnadtZ2qJNKvl3sLZnaR1Sb31u-oCbng9fr_AoiF0YaPJtWVuoObPely2TNvLbCTurDTNc-uarFtRnLXgvcQJdgAKW?purpose=fullsize)

![Deep learning: Convolutional Neural Networks for medical image classification](https://images.openai.com/static-rsc-4/hiPbxI_QdaWT-4jMqcX0fDdAgv_fICVl2y3m8Gt9goJYlhS9DYA66yogAuY4Lp7Yi4wpt9HCotMeqCMiJCBjbMSFgP-U6Y5J2CH_b1Oi6Mx2X_6miAyLpI2MPrfPMeCKUON_UVLnQiK1l98M8_sAvIAK9630wtHMxlibyy9LJgYv86rhNBiMOFXuDg182XdL?purpose=fullsize)

![Artificial Neural Networks (ANN): Understanding the Complete Architecture | by Learner | May, 2026 | Medium](https://images.openai.com/static-rsc-4/nEHeFc_T7DCIkgzGUdrRz7CrFlNfaKv9vDsFjRK0h7yyELq3sBMcfg9guc4cQ3DWXvx65rzQk1RdWyKbF2NXOddwzEJsioSDfWTWkPoluuuuHc_h9WinZfY5YF5qxy3UOUgLcaY_l8-AWu38QW01PdLnvZoeqUjdjYsHEbCbimnSs_9EE3I82E60L-dzxToH?purpose=fullsize)

![Convolutional Neural Network: Layers, Types, & More](https://images.openai.com/static-rsc-4/WxYhxPRcwcBRElMba5eJ0o54I26zB9ZAu1tfQPpUcylrnw6g0uvgo4cePbAMTeKADpUyOB02uGbBmHkSPKU1zntrcM-Ggw5ddzPYKv1LLQuu1dr44YwT9S1izsGyKhM94g1BkAwjuO1Z8P4ce8TK1JCTsFfARepT82bp02_JKHKB1fya-yrmFOl8F2kuQ70V?purpose=fullsize)

![CNN Padding: Valid vs. Same Explained! - Euron Daily | Euron Community](https://images.openai.com/static-rsc-4/G1TaVcYXXnKqWB_JxkEDyNnVDhvAYs-YevbBjiMMkeWOu4YxpGCHFpAdOyr2RL3U4iormTf2WmZ-_KJsXcmzeQZIzyLm7v2RqU6NLujyoZS1_iz7N4hXZTCPbZYkH0fffy484o6BiXSEEtM0X0WAGgiM3DFL3R0uvsJaObVwXW2dwV35bANaWW4_LxhneVbN?purpose=fullsize)

![01. Multi-layer Perceptrons | KCnote Dev Blog](https://images.openai.com/static-rsc-4/YsPuhyU4tU40eflbmW5zmjBEjkuSAVZUjH9Lc9a7miBHyJGkxcfiFiRJuUr9XODDndW4ViMX3aPfMJ0MwDn76JyG36xai8B_uPaUzOMtEQoeZl4FGEMS68vu3dOAemklpNeumpASvJlp4SqEB2uVQFslsDboOw9HFFniPsJWrcNyS25jQgLp7IB6G42Pefkg?purpose=fullsize)

![Convolutional Neural Network Models - Speaker Deck](https://images.openai.com/static-rsc-4/20e6VQG28DJz98bNYIopABbw0KT5uQGzHF638jDf0rgvhUv0baWufaemJPm9J3JuBeFJfJHUE1Ogzx2J9KbnFjewkw2iZhyTr6xiQi2HrUNNoMlzHaaR52Z07hRMYfZBIt_YAcd7DKr0ZuPXz8tKXmM2uQR5HXVIpKEjrA4R4jgn4tJcR7Gt4gosU23MPxSe?purpose=fullsize)

![CNN Introduction](https://images.openai.com/static-rsc-4/gbCikrDOpBIGLkVzMQ5Qc_uOo0qaDXY5dj-QuIHxjGL3d3Ei64RjhNGx2Qeee8JCwaiNC63dKs-v4OEWAVVAUmTbwjiUsGLYE5nPibvoeAYl5f90jVncGoivnOvKwtPIh3KPz0-qc6l9emod1QIdmXoHdW7mEyZ3S5mO4j0CxZ5jSKQUfkK3MwGGQnnSlIF5?purpose=fullsize)

![Layers in Artificial Neural Networks (ANN) - GeeksforGeeks](https://images.openai.com/static-rsc-4/kP8YuGCI1D7zxMUo6ebrgfCQJaHriV5xnJ7R-LFdqJeaXtdmyh8iHN8m4W8KGgjqX0LuqqoLBDARwo6JED4ENJ-uDcCBH0A8PySak_lFnwK92HXnrHWgKi2Uo0REhp_ppI1xUcLj3dYApukrEhQixi9mMAQQ54hFkpfsJpDO4TeHhFCA140-6REGJ8Lg6jF2?purpose=fullsize)

![The Flattening and Full Connection Steps of Convolutional Neural Networks | Nick McCullum](https://images.openai.com/static-rsc-4/sw3HHapRmDCJKmEMxk7UvdUfXO3IjF6jOw9Aq52505Dpg1h00gELpjCE4XVpcz8RTGKlWv3i8RXr9ygoTO1-GASuvY7HI9QbrHjN5yDaIsPLWY-cmtL1haof4mo91q-hbmdrt41F4qTsPLh2CmjvAHqlRAbN7p7R9MJQVLN64Jg9zRJpUhoPfIWsUpYwUIoM?purpose=fullsize)

---