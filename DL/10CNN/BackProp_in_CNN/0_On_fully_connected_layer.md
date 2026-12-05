# Backpropagation in Fully Connected Layer (CNN)

The Fully Connected (FC) layer is the final major component of a traditional CNN architecture. It takes the features extracted by convolution and pooling layers and uses them to perform classification or prediction.

Backpropagation in the Fully Connected layer calculates gradients for weights and biases and propagates errors backward to the previous layers.

Let's understand it step by step, including forward propagation, mathematical derivations, numerical examples, and weight updates.

# 1. What is a Fully Connected Layer?

A Fully Connected layer is a neural network layer in which every neuron is connected to every neuron in the previous layer.

It is also called a **Dense Layer**\.

For example, suppose the Flatten layer produces four features\:

$$
X=[x_1,x_2,x_3,x_4]
$$

These features are connected to three neurons in the Fully Connected layer.
![](../../images/ann.jpg)
Each connection has its own weight, and each neuron has a bias.

The main purpose of the Fully Connected layer is to\:

1. Combine features extracted by convolutional layers.
2. Learn relationships between different features.
3. Perform classification or regression.
4. Generate the final prediction.

# 2. Forward Propagation in Fully Connected Layer

Before understanding backpropagation, we need to understand how data flows through the Fully Connected layer.

Suppose the Flatten layer provides the following input\:

$$
X=
\begin{bmatrix}
1\\
2
\end{bmatrix}
$$

Assume the Fully Connected layer contains two neurons.

The weights are\:

$$
W=
\begin{bmatrix}
0.2 & 0.3\\
0.4 & 0.5
\end{bmatrix}
$$

Bias\:

$$
b=
\begin{bmatrix}
0.1\\
0.2
\end{bmatrix}
$$

The forward propagation equation is\:

$$
\boxed{Z=WX+b}
$$

Substituting the values\:

$$
Z=
\begin{bmatrix}
0.2 & 0.3\\
0.4 & 0.5
\end{bmatrix}
\begin{bmatrix}
1\\
2
\end{bmatrix}
+
\begin{bmatrix}
0.1\\
0.2
\end{bmatrix}
$$

For the first neuron\:

$$
z_1=(0.2\times1)+(0.3\times2)+0.1
$$

$$
z_1=0.9
$$

For the second neuron\:

$$
z_2=(0.4\times1)+(0.5\times2)+0.2
$$

$$
z_2=1.6
$$

Therefore\:

$$
Z=
\begin{bmatrix}
0.9\\
1.6
\end{bmatrix}
$$

Now suppose the activation function is ReLU\:

$$
ReLU(z)=\max(0,z)
$$

Since both values are positive\:

$$
A=
\begin{bmatrix}
0.9\\
1.6
\end{bmatrix}
$$

These activations are passed to the next layer.

# 3. Backpropagation in Fully Connected Layer

Backpropagation begins when the network calculates the difference between its predicted output and the actual target.

This difference is measured using a Loss Function.

The objective is to minimize the loss by adjusting the weights and biases.

Backpropagation in the Fully Connected layer involves four main steps\:

1. Calculate the output error.
2. Calculate gradients with respect to weights.
3. Calculate gradients with respect to biases.
4. Propagate gradients to the previous layer.

Let's understand each step.

## Step 1: Calculate the Output Error

Suppose the predicted output of the network is\:

$$
\hat{Y}=0.8
$$

And the actual target value is\:

$$
Y=1
$$

For simplicity, assume we use Mean Squared Error (MSE)\:

$$
L=\frac{1}{2}(Y-\hat{Y})^2
$$

Substituting\:

$$
L=\frac{1}{2}(1-0.8)^2
$$

$$
L=\frac{1}{2}(0.04)
$$

$$
\boxed{L=0.02}
$$

Now we calculate the derivative of loss with respect to predicted output\:

$$
\frac{\partial L}{\partial \hat{Y}}
=
\hat{Y}-Y
$$

$$
=0.8-1
$$

$$
\boxed{\frac{\partial L}{\partial \hat{Y}}=-0.2}
$$

This value represents the output error gradient.

The gradient is propagated backward through the network.

## Step 2: Calculate Gradient with Respect to Weights

This is one of the most important steps in Fully Connected backpropagation.

Recall the forward propagation equation\:

$$
Z=WX+b
$$

The activation function is\:

$$
A=f(Z)
$$

Using the chain rule\:

$$
\frac{\partial L}{\partial W}
=
\frac{\partial L}{\partial A}
\times
\frac{\partial A}{\partial Z}
\times
\frac{\partial Z}{\partial W}
$$

Since\:

$$
\frac{\partial Z}{\partial W}=X
$$

We get\:

$$
\boxed{
\frac{\partial L}{\partial W}
=
\delta X^T
}
$$

Where\:

- $\delta$ \= Error gradient with respect to the pre-activation value $Z$\.
- $X$ \= Input to the Fully Connected layer.
- $X^T$ \= Transpose of the input vector.

For a neuron with ReLU activation\:

$$
\delta=
\frac{\partial L}{\partial A}
\times ReLU'(Z)
$$

The derivative of ReLU is\:

$$
ReLU'(Z)=
\begin{cases}
1 & Z>0\\
0 & Z\leq0
\end{cases}
$$

Thus, when the neuron is active, the incoming gradient passes through unchanged.

**Numerical example\:**

Suppose\:

$$
X=
\begin{bmatrix}
1\\
2
\end{bmatrix}
$$

And the error gradient for the two neurons is\:

$$
\delta=
\begin{bmatrix}
0.1\\
0.2
\end{bmatrix}
$$

The weight gradient becomes\:

$$
\frac{\partial L}{\partial W}
=
\begin{bmatrix}
0.1\\
0.2
\end{bmatrix}
\begin{bmatrix}
1 & 2
\end{bmatrix}
$$

Therefore\:

$$
\boxed{
\frac{\partial L}{\partial W}
=
\begin{bmatrix}
0.1 & 0.2\\
0.2 & 0.4
\end{bmatrix}
}
$$

This matrix represents the gradient of each weight.

## Step 3: Calculate Gradient with Respect to Bias

Bias is another learnable parameter in the Fully Connected layer.

The bias gradient is calculated directly from the error gradient.

Mathematically\:

$$
\boxed{
\frac{\partial L}{\partial b}=\delta
}
$$

Using our example\:

$$
\delta=
\begin{bmatrix}
0.1\\
0.2
\end{bmatrix}
$$

Therefore\:

$$
\boxed{
\frac{\partial L}{\partial b}
=
\begin{bmatrix}
0.1\\
0.2
\end{bmatrix}
}
$$

For a batch of multiple training examples, the bias gradients are summed or averaged across the batch, depending on the loss reduction.

## Step 4: Calculate Gradient with Respect to Input

This step is important because the Fully Connected layer is connected to the Flatten layer, which receives the gradients during backpropagation.

The Fully Connected layer must calculate how much each input feature contributed to the loss.

Using the chain rule\:

$$
\frac{\partial L}{\partial X}
=
\frac{\partial L}{\partial Z}
\times
\frac{\partial Z}{\partial X}
$$

Since\:

$$
Z=WX+b
$$

We get\:

$$
\boxed{
\frac{\partial L}{\partial X}
=
W^T\delta
}
$$

Where\:

- $W^T$ \= Transpose of the weight matrix.
- $\delta$ \= Error gradient.
- $\frac{\partial L}{\partial X}$ \= Gradient passed to the previous layer.

Using our example\:

$$
W=
\begin{bmatrix}
0.2 & 0.3\\
0.4 & 0.5
\end{bmatrix}
$$

Therefore\:

$$
W^T=
\begin{bmatrix}
0.2 & 0.4\\
0.3 & 0.5
\end{bmatrix}
$$

And\:

$$
\delta=
\begin{bmatrix}
0.1\\
0.2
\end{bmatrix}
$$

Substituting\:

$$
\frac{\partial L}{\partial X}
=
\begin{bmatrix}
0.2 & 0.4\\
0.3 & 0.5
\end{bmatrix}
\begin{bmatrix}
0.1\\
0.2
\end{bmatrix}
$$

For the first input\:

$$
(0.2\times0.1)+(0.4\times0.2)
=0.1
$$

For the second input\:

$$
(0.3\times0.1)+(0.5\times0.2)
=0.13
$$

Therefore\:

$$
\boxed{
\frac{\partial L}{\partial X}
=
\begin{bmatrix}
0.1\\
0.13
\end{bmatrix}
}
$$

This gradient is passed to the previous Flatten layer.

The Flatten layer reshapes it back into the original feature-map dimensions.

# 4. Updating Weights and Biases

After calculating the gradients, the network updates the weights and biases using an optimization algorithm such as Gradient Descent, SGD, Adam, or RMSprop.

The basic gradient descent formula is\:

**Weight update\:**

$$
\boxed{
W_{\text{new}}
=
W_{\text{old}}-
\eta\frac{\partial L}{\partial W}
}
$$

**Bias update\:**

$$
\boxed{
b_{\text{new}}
=
b_{\text{old}}-
\eta\frac{\partial L}{\partial b}
}
$$

Where\:

- $W_{\text{old}}$ \= Original weights.
- $W_{\text{new}}$ \= Updated weights.
- $\eta$ \= Learning rate.
- $\frac{\partial L}{\partial W}$ \= Weight gradient.
- $b$ \= Bias.

**Numerical example\:**

Suppose the learning rate is\:

$$
\eta=0.1
$$

Original weights\:

$$
W=
\begin{bmatrix}
0.2 & 0.3\\
0.4 & 0.5
\end{bmatrix}
$$

Weight gradients\:

$$
\frac{\partial L}{\partial W}
=
\begin{bmatrix}
0.1 & 0.2\\
0.2 & 0.4
\end{bmatrix}
$$

Updated weights\:

$$
W_{\text{new}}
=
\begin{bmatrix}
0.2 & 0.3\\
0.4 & 0.5
\end{bmatrix}
-
0.1
\begin{bmatrix}
0.1 & 0.2\\
0.2 & 0.4
\end{bmatrix}
$$

$$
\boxed{
W_{\text{new}}
=
\begin{bmatrix}
0.19 & 0.28\\
0.38 & 0.46
\end{bmatrix}
}
$$

Similarly, the bias values are updated using their gradients.

This process helps the neural network reduce its prediction error over multiple training iterations.

---

# 5. Complete Backpropagation Flow in Fully Connected Layer

**Predicted Output**

Compare prediction with actual target

**Calculate Loss**

MSE, Cross-Entropy, etc.

**Calculate Error Gradient (δ)**

Apply chain rule and activation derivative

**Weight Gradient**

$\frac{\partial L}{\partial W}=\delta X^T$

**Bias Gradient**

$\frac{\partial L}{\partial b}=\delta$

**Update Weights and Biases**

Using Gradient Descent or another optimizer

**Calculate Input Gradient**

$\frac{\partial L}{\partial X}=W^T\delta$

Pass gradient to Flatten layer

# 6. Important Formulas for Exams

| Operation | Formula |
|--------|--------|
| Forward propagation | $Z=WX+b$ |
| Activation | $A=f(Z)$ |
| Error gradient | $\delta=\frac{\partial L}{\partial A}f'(Z)$ |
| Weight gradient | $\frac{\partial L}{\partial W}=\delta X^T$ |
| Bias gradient | $\frac{\partial L}{\partial b}=\delta$ |
| Input gradient | $\frac{\partial L}{\partial X}=W^T\delta$ |
| Weight update | $W=W-\eta\frac{\partial L}{\partial W}$ |
| Bias update | $b=b-\eta\frac{\partial L}{\partial b}$ |

*Note\:* These formulas use a single training example and column-vector convention. For a batch, gradients are accumulated or averaged over examples.

# 7. Difference Between Backpropagation in CNN Layers

| Layer | Backpropagation operation |
|--------|--------|
| Fully Connected | Calculates weight, bias and input gradients |
| Flatten | Reshapes gradients |
| Max Pooling | Routes gradients to maximum positions |
| Convolution | Calculates filter, bias and input gradients |

**Key concept\:** The Fully Connected layer learns how to combine extracted image features to make predictions. During backpropagation, it calculates the gradients of its weights and biases and sends the input gradient backward through the Flatten layer to the convolutional feature extractor.

---

## 8. Python Implementation (Keras)

Here is a simple example of a CNN containing a Fully Connected layer\:

```python
import tensorflow as tf
from tensorflow.keras import layers, models

model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),

    # Convolution
    layers.Conv2D(32, (3, 3), activation='relu'),

    # Pooling
    layers.MaxPooling2D((2, 2)),

    # Flatten
    layers.Flatten(),

    # Fully Connected Layer
    layers.Dense(128, activation='relu'),

    # Output Layer
    layers.Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
```

During training\:

```python
model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=32
)
```

TensorFlow automatically performs\:

1. Forward propagation.
2. Loss calculation.
3. Backpropagation using automatic differentiation.
4. Weight and bias updates using Adam.

You do not need to manually calculate the gradients when training with Keras.

---

**Final takeaway\:** In the Fully Connected layer, backpropagation calculates the error gradient, weight gradient, bias gradient, and input gradient. The weights and biases are updated to minimize the loss, while the input gradient is passed backward to the Flatten layer.
