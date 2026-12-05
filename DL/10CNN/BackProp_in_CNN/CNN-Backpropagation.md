

# Backpropagation in Convolutional Neural Networks (CNN) – Detailed Notes

## 1. Introduction to Backpropagation in CNN

**Backpropagation (Backward Propagation of Errors)** is an optimization algorithm used to train Convolutional Neural Networks (CNNs) by calculating the gradients of the loss function with respect to the network's learnable parameters (weights and biases).

It helps a CNN learn by adjusting its filters (kernels), biases, and fully connected layer weights to minimize prediction errors.

In simple terms\:

- **Forward propagation\:** The CNN makes a prediction using the input image.
- **Loss calculation\:** The predicted output is compared with the actual output to calculate the error.
- **Backward propagation\:** The error is propagated backward through the network to calculate gradients.
- **Weight update\:** The filters and weights are adjusted using an optimization algorithm such as Gradient Descent or Adam.

The process repeats over multiple iterations until the model learns the patterns in the training data.

## 2. Why is Backpropagation Required in CNN?

A CNN contains several learnable parameters, particularly\:

- Convolutional filters (kernels).
- Bias values associated with filters.
- Fully connected layer weights.
- Fully connected layer biases.

Initially, these parameters are usually initialized with random values. Therefore, the CNN may produce incorrect predictions.

Backpropagation helps the network determine\:

1. How much each parameter contributes to the prediction error.
2. How each filter should be adjusted.
3. Which direction the weights should move to reduce the loss.
4. How to improve prediction accuracy during training.

**Important\:** Backpropagation calculates gradients, while an optimizer such as SGD or Adam uses those gradients to update the parameters.

---

## 3. Working Process of Backpropagation in CNN

![](../images/cnn/back_prop/back_prop_cnn.jpg)
Backpropagation in CNN generally involves the following stages\:

1. Forward propagation.
2. Loss calculation.
3. Backpropagation through fully connected layers.
4. Backpropagation through the output of the flattening layer.
5. Backpropagation through pooling layers.
6. Backpropagation through convolutional layers.
7. Gradient calculation and weight updates.

Let's understand each stage.

## 4. Step 1: Forward Propagation

Forward propagation is the process of passing input data through the CNN to generate a prediction.

Consider a CNN architecture\:

**Input Image**

32 × 32 × 3

**Convolution + ReLU**

Feature extraction

**Pooling Layer**

Spatial dimension reduction

**Flatten Layer**

**Fully Connected Layer**

**Output Prediction**

### A. Convolution operation

The convolution layer applies filters (kernels) to the input image to extract features.

For example\:

- Early layers detect edges and lines.
- Middle layers detect shapes and textures.
- Deeper layers detect complex objects and patterns.

The convolution operation is mathematically represented as\:

$$
Z(i,j)=\sum_m\sum_n X(i+m,j+n)K(m,n)+b
$$

Where\:

- $X$ \= Input feature map.
- $K$ \= Convolution kernel/filter.
- $b$ \= Bias.
- $Z$ \= Output feature map.

### B. Activation function (ReLU)

After convolution, an activation function such as ReLU introduces non-linearity.

$$
ReLU(x)=\max(0,x)
$$

It converts negative values into zero while keeping positive values unchanged.

### C. Pooling operation

Pooling reduces the spatial dimensions of feature maps.

For example, Max Pooling selects the maximum value from a particular region.
![](../images/cnn/back_prop/max_pool.jpg)

### D. Flattening

The multidimensional feature maps are converted into a one-dimensional vector.

### E. Fully Connected Layer

The flattened features are passed into fully connected layers to perform classification.

Finally, the output layer generates prediction probabilities using an activation function such as Softmax.

---

## 5. Step 2: Loss Calculation

After forward propagation, the predicted output is compared with the actual target value.

The difference between the predicted and actual output is measured using a loss function.

For classification problems, **Categorical Cross-Entropy** is commonly used.

$$
L=-\sum_{i=1}^{C}y_i\log(\hat y_i)
$$

Where\:

- $L$ \= Loss.
- $C$ \= Number of classes.
- $y_i$ \= Actual target value.
- $\hat y_i$ \= Predicted probability.

### Example

Suppose a CNN classifies an image into three categories\:

| Class | Actual | Predicted |
|--------|--------|--------|
| Cat | 1 | 0.70 |
| Dog | 0 | 0.20 |
| Bird | 0 | 0.10 |

The actual class is Cat, but the model predicts Cat with a probability of 0.70.

The cross-entropy loss becomes\:

$$
L=-\log(0.70)
$$

$$
L\approx0.357
$$

The objective of backpropagation is to adjust the network parameters to reduce this loss.

---

## 6. Step 3: Backpropagation Through Fully Connected Layers

After calculating the loss, the network starts propagating the error backward.

The first stage is calculating gradients for the fully connected layers.

Consider a neuron\:

$$
z=wx+b
$$

$$
a=f(z)
$$

Where\:

- $w$ \= Weight.
- $x$ \= Input.
- $b$ \= Bias.
- $f(z)$ \= Activation function.

Using the chain rule, the gradient of the loss with respect to the weight is\:

$$
\frac{\partial L}{\partial w}
=
\frac{\partial L}{\partial a}
\times
\frac{\partial a}{\partial z}
\times
\frac{\partial z}{\partial w}
$$

Since\:

$$
\frac{\partial z}{\partial w}=x
$$

Therefore\:

$$
\boxed{
\frac{\partial L}{\partial w}
=
\frac{\partial L}{\partial a}
f'(z)x
}
$$

This tells us how much the loss changes when a particular weight changes.

The gradient is then used to update the weights.

$$
w_{new}=w_{old}-\eta\frac{\partial L}{\partial w}
$$

Where $\eta$ represents the learning rate.

---

## 7. Step 4: Backpropagation Through Flatten Layer

The flatten layer converts multidimensional feature maps into a one-dimensional vector.

For example\:

$$
2\times2\times2 \rightarrow 8
$$

During backpropagation, the gradients are reshaped back into their original feature-map dimensions.

For example\:

$$
8\rightarrow2\times2\times2
$$

**Important\:** Flattening does not have trainable weights or biases. Its backward operation simply rearranges the gradients into the original tensor shape.

This allows the gradients to propagate into the pooling and convolutional layers.

---

## 8. Step 5: Backpropagation Through Pooling Layers

Pooling layers reduce the spatial dimensions of feature maps.

During backpropagation, the gradients must be distributed to the appropriate input positions.

There are two common types of pooling\:

### A. Max Pooling Backpropagation

Max pooling selects the maximum value from a particular region.

During backpropagation, the gradient is passed only to the position that produced the maximum value during forward propagation.

All other positions receive zero gradients.
![](../images/cnn/back_prop/back_prop_pooling.jpg)

**Example\:**

Consider the input matrix\:

$$
X=
\begin{bmatrix}
1&3\\
2&4
\end{bmatrix}
$$

Max pooling selects\:

$$
Y=\max(1,3,2,4)=4
$$

Suppose the incoming gradient is 5.

The gradient matrix becomes\:

$$
\frac{\partial L}{\partial X}
=
\begin{bmatrix}
0&0\\
0&5
\end{bmatrix}
$$

Only the position containing the maximum value receives the gradient.

### B. Average Pooling Backpropagation

Average pooling calculates the average value of the input region.

For a 2 × 2 region\:

$$
Y=\frac{x_1+x_2+x_3+x_4}{4}
$$

During backpropagation, the incoming gradient is distributed equally among all four positions.

If the incoming gradient is 8\:

$$
\frac{\partial L}{\partial X}
=
\begin{bmatrix}
2&2\\
2&2
\end{bmatrix}
$$

Each input receives a gradient of 2.

---

## 9. Step 6: Backpropagation Through Convolutional Layers

(Most important part of CNN backpropagation)

The convolutional layer contains learnable filters (kernels) and biases.

During backpropagation, the network calculates gradients for\:

1. Convolutional filters.
2. Bias values.
3. Input feature maps.

These gradients help update the filters so that the CNN can extract more useful features.

Let's understand the mathematical process.

### A. Gradient with respect to the filter (kernel)

Consider a convolution operation\:

$$
Z(i,j)=\sum_m\sum_n X(i+m,j+n)K(m,n)+b
$$

The gradient of the loss with respect to the kernel is\:

$$
\boxed{
\frac{\partial L}{\partial K(m,n)}
=
\sum_i\sum_j
\frac{\partial L}{\partial Z(i,j)}
X(i+m,j+n)
}
$$

Where\:

- $X$ \= Input feature map.
- $K$ \= Kernel/filter.
- $\frac{\partial L}{\partial Z}$ \= Incoming gradient from the next layer.

**Explanation\:**

The gradient of each kernel element depends on the input values it multiplies and the gradients received from the output feature map.

The gradients from all positions where the kernel was applied are accumulated.

This is important because the same filter is reused across the entire image.

### B. Gradient with respect to bias

The bias is added to every output position of a feature map.

Therefore, its gradient is the sum of the gradients from all output positions.

$$
\boxed{
\frac{\partial L}{\partial b}
=
\sum_i\sum_j
\frac{\partial L}{\partial Z(i,j)}
}
$$

### C. Gradient with respect to the input feature map

The gradient with respect to the input tells us how much each input element contributed to the loss.

$$
\boxed{
\frac{\partial L}{\partial X}
=
\text{Gradient propagated through the kernel}
}
$$

Mathematically, this involves a full convolution of the output gradient with the appropriately rotated kernel, with padding and stride handled according to the forward operation.

This is sometimes described as a transposed convolution operation, although it is more precisely the input-gradient operation of convolution.

### D. ReLU Backpropagation

If ReLU was applied after convolution, its derivative must also be considered.

$$
ReLU'(x)=
\begin{cases}
1 & x>0\\
0 & x\leq0
\end{cases}
$$

Therefore\:

- Positive input values allow gradients to pass.
- Negative input values block gradients.
- At zero, the derivative is conventionally taken as zero.

The gradient is multiplied by the ReLU derivative before being propagated to the convolution operation.

---

## 10. Step 7: Updating Weights and Filters

After calculating gradients, the optimizer updates the learnable parameters.

The most basic update rule is Gradient Descent\:

$$
\boxed{
W_{new}=W_{old}-\eta\frac{\partial L}{\partial W}
}
$$

Similarly, for convolutional filters\:

$$
K_{new}=K_{old}-\eta\frac{\partial L}{\partial K}
$$

And for biases\:

$$
b_{new}=b_{old}-\eta\frac{\partial L}{\partial b}
$$

Where\:

- $W$ \= Weights.
- $K$ \= Convolution kernel.
- $b$ \= Bias.
- $\eta$ \= Learning rate.

This process is repeated for multiple batches and epochs until the model achieves satisfactory performance.

---

## 11. Complete Backpropagation Flow in CNN

The following diagram summarizes the entire process\:
![](../images/cnn/back_prop/back_prop_flow.jpg)

| Layer | Forward operation | Backward operation |
|--------|--------|--------|
| Input | Receives image | Receives input gradients |
| Convolution | Applies filters | Calculates filter, bias and input gradients |
| ReLU | Removes negative values | Blocks gradients for inactive neurons |
| Pooling | Reduces dimensions | Routes or distributes gradients |
| Flatten | Converts to vector | Reshapes gradients |
| Fully Connected | Performs classification | Calculates weight and bias gradients |
| Output | Produces prediction | Calculates loss gradients |

**Overall process\:**

1. Input image is passed through the CNN.
2. Convolution and pooling extract features.
3. Fully connected layers generate predictions.
4. Loss function calculates prediction error.
5. Gradients are calculated using the chain rule.
6. Gradients propagate backward through each layer.
7. Convolution filters and fully connected weights are updated.
8. The process repeats for the next training iteration.

---

# 12. Practical Implementation of CNN Backpropagation

In practice, we generally do not manually calculate all gradients. Deep learning frameworks such as TensorFlow and PyTorch automatically perform backpropagation using automatic differentiation.

### A. CNN Backpropagation using TensorFlow/Keras

```python
import tensorflow as tf
from tensorflow.keras import layers, models

# Create CNN model
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),

    layers.Conv2D(
        32, (3, 3),
        activation='relu'
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(128, activation='relu'),

    layers.Dense(10, activation='softmax')
])

# Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Training
model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=32
)
```

**What happens internally?**

During `model.fit()`\:

1. TensorFlow performs forward propagation.
2. It calculates the loss.
3. Automatic differentiation calculates gradients through backpropagation.
4. Adam updates the weights and convolution filters.
5. The process repeats for all batches and epochs.

### B. CNN Backpropagation using PyTorch

```python
import torch
import torch.nn as nn
import torch.optim as optim

# Define CNN
class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 32, 3)

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(32 * 13 * 13, 128)

        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):

        x = torch.relu(self.conv1(x))

        x = self.pool(x)

        x = torch.flatten(x, 1)

        x = torch.relu(self.fc1(x))

        x = self.fc2(x)

        return x

model = CNN()

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# Training loop
for images, labels in train_loader:

    # Forward propagation
    outputs = model(images)

    # Calculate loss
    loss = criterion(outputs, labels)

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()
```

**Important PyTorch functions\:**

| Function | Purpose |
|--------|--------|
| `model(images)` | Forward propagation |
| `criterion()` | Calculates loss |
| `optimizer.zero_grad()` | Clears previously accumulated gradients |
| `loss.backward()` | Calculates gradients using backpropagation |
| `optimizer.step()` | Updates weights and filters |

Note that PyTorch's `CrossEntropyLoss` internally handles the appropriate classification loss calculation from logits, so a separate Softmax layer is not required.

---

## 13. Challenges in Backpropagation in CNN

Although backpropagation is effective, CNNs can face several challenges during training.

| Challenge | Explanation | Solution |
|--------|--------|--------|
| Vanishing gradients | Gradients become extremely small in deep networks | ReLU, Batch Normalization, suitable architecture |
| Exploding gradients | Gradients become excessively large | Gradient clipping, proper initialization |
| Overfitting | Model performs well on training data but poorly on unseen data | Dropout, data augmentation, regularization |
| High computational cost | Convolution operations require significant computation | GPUs, efficient architectures |
| Poor weight initialization | Can cause unstable or slow training | He initialization, Xavier initialization |

---

## 14. Difference Between Backpropagation in ANN and CNN

| Basis | ANN | CNN |
|--------|--------|--------|
| Architecture | Fully connected layers | Convolution, pooling and fully connected layers |
| Parameters | Individual weights and biases | Shared filters, biases and dense weights |
| Gradient calculation | Gradients calculated for individual connections | Gradients calculated for shared convolution filters and other parameters |
| Weight sharing | Generally absent | Present in convolution layers |
| Spatial information | Usually flattened input | Spatial structure preserved in convolution layers |
| Computational complexity | Can have many parameters | Often fewer parameters due to weight sharing |
| Applications | General prediction and classification | Image recognition, object detection and computer vision |

## 15. Conclusion

Backpropagation is an essential process for training CNNs. It enables the network to learn important image features by calculating gradients of the loss function with respect to its learnable parameters.

Unlike a traditional ANN, CNN backpropagation must handle convolution filters, shared weights, pooling operations and multidimensional feature maps.

By repeatedly performing forward propagation, calculating loss, propagating gradients backward and updating weights, a CNN gradually improves its ability to recognize and classify images.

---

## Important points for examination

- Backpropagation is based on the **chain rule of differentiation**\.
- It calculates gradients of the loss function with respect to network parameters.
- Convolutional filters are updated using calculated gradients.
- Max pooling propagates gradients only to the maximum-value positions.
- Average pooling distributes gradients equally across the pooling region.
- ReLU blocks gradients for inactive neurons.
- Gradient Descent, SGD and Adam are optimizers used to update parameters.
- Backpropagation is performed automatically by frameworks such as TensorFlow and PyTorch.

**Remember the key distinction\:** Forward propagation extracts features and generates predictions, whereas backward propagation calculates how the learnable parameters should change to reduce prediction error.

![Checking your browser - reCAPTCHA](https://images.openai.com/static-rsc-4/QJJTET1pDdFefzB_V5j-7NHFamJB_xCjV358VVC3jvM2GeBeoT4N615WGd201zrYTDptyTb3hCzGiEdBReu07BKJgQ6IrJIXElFa1kPV0s-VL1ddSnycnjovYaTFb09cUqlZUBfQPQpY0ki2H9kX-jpkzO4YdATCaGFlDtN93kWQSbwpE7TJo_UtZeQzQcNw?purpose=fullsize)

![Seeing the World: A Beginner's Guide to Convolutional Neural Networks (CNNs) with PyTorch - DEV Community](https://images.openai.com/static-rsc-4/jXO5eOrK5rFPmoQNyj8Gt_JQoShno-dn6wogDIk09ZgFI4dFvoFOOQnmvol8M6q8jZFIu5ZyWThFsgyf0_LBEQgF3M-fLszczcKN_2j9moDJ03HDOvWtpqU9LRasoRsDKdbTnR6ShNWbwi0ugem-kiuhMT6TEHc0p8SMFJpp-5IMndleCS0_5t6U5WadIKPb?purpose=fullsize)

![Backpropagation in a Convolutional Neural Network](https://images.openai.com/static-rsc-4/_Ish74QOAJ0gxwcq8-j107NLuy2M-6YbnmkS7jKdMQkOMxDnlB0T60nSNFrraHFpxaeJYm6g_KGjaEvQ63s4k57WAZxUep3dKlFCQjKm1yNZp48ZxROA9MfxZ6Vr6-WA9D7A1hIWkDnhMmqn9OB_KVcJsdGG7eOhpRygxFesUEf23dxdtTxfWdsJtUKF9dlV?purpose=fullsize)

![Convolutional Neural Networks Explained Simply - AI Photo Generator](https://images.openai.com/static-rsc-4/jwv6lUSl3wfjAlKAcJuKDazjyYMLOTH_mZQKMgwQY17Q286DFals-gu25G98Zjr345Vr-SQ7GKE27iIXnba4HkhwyNE13GMc_RunzffMtACCS4JFOnvWT5rILFkg3Jl7d4ECj0-5HqUUep-Y29BpfY55nkR36N59WZ6v1GZeP6xorWt7Qie1vb78Kz-eQZK4?purpose=fullsize)

---
Powered by [AI Exporter](https://saveai.net)