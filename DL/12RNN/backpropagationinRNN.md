
# Backpropagation in Recurrent Neural Networks (RNN) – Detailed Notes

## 1. Introduction

**Backpropagation in Recurrent Neural Networks (RNNs)** is the learning process through which an RNN adjusts its weights and biases to minimize the difference between predicted outputs and actual target values.

Unlike a traditional Artificial Neural Network (ANN), an RNN contains recurrent connections that allow information to flow from one time step to the next.

Therefore, during backpropagation, the network must calculate gradients not only across layers but also across different time steps.

This process is called **Backpropagation Through Time (BPTT).**

### Why is backpropagation needed in RNN?

- To calculate the prediction error.
- To determine how much each weight contributes to the error.
- To update weights and biases.
- To learn temporal dependencies in sequential data.
- To improve predictions over multiple training iterations.

## 2. Understanding RNN before Backpropagation

An RNN processes sequential data one element at a time.

For example, consider the sentence\:

"Deep Learning is interesting"

The RNN processes each word sequentially\:

- Time step 1: Deep
- Time step 2: Learning
- Time step 3: is
- Time step 4: interesting

At every time step, the RNN maintains a hidden state that carries information from previous time steps.

An RNN consists of three important components\:

1. **Input\:** $x_t$ – Current input at time step $t$\.
2. **Hidden state\:** $h_t$ – Stores information from previous time steps and current input.
3. **Output\:** $y_t$ – Prediction generated at the current time step.

### Forward propagation equations

The hidden state is calculated as\:

$$
h_t=f(W_{xh}x_t+W_{hh}h_{t-1}+b_h)
$$

Where\:

- $x_t$ \= Current input.
- $h_t$ \= Current hidden state.
- $h_{t-1}$ \= Previous hidden state.
- $W_{xh}$ \= Input-to-hidden weight matrix.
- $W_{hh}$ \= Hidden-to-hidden recurrent weight matrix.
- $b_h$ \= Hidden layer bias.
- $f$ \= Activation function, usually tanh or ReLU.

The output is calculated as\:

$$
y_t=g(W_{hy}h_t+b_y)
$$

Where\:

- $W_{hy}$ \= Hidden-to-output weight matrix.
- $b_y$ \= Output bias.
- $g$ \= Output activation function, such as softmax or sigmoid.

The output is compared with the actual target to calculate the loss.

---

## 3. What is Backpropagation Through Time (BPTT)?

**Backpropagation Through Time (BPTT)** is the algorithm used to train recurrent neural networks by propagating errors backward through the sequence of time steps.

In a normal feedforward neural network, errors are propagated backward through layers.

However, in an RNN, the same recurrent weights are reused at every time step.

Therefore, BPTT first unfolds the RNN into a feedforward-like structure across time and then applies the backpropagation algorithm.

### Main idea of BPTT

Suppose an RNN processes three time steps\:

$$
x_1\rightarrow x_2\rightarrow x_3
$$

During forward propagation\:

$$
h_1\rightarrow h_2\rightarrow h_3
$$

Each hidden state depends on the previous hidden state.

During backward propagation, the error travels in the opposite direction\:

$$
h_3\rightarrow h_2\rightarrow h_1
$$

This allows the network to understand how earlier hidden states and weights contributed to the final prediction error.

### Steps involved in BPTT

1. **Unfold the RNN\:** Expand the recurrent network across all time steps.
2. **Forward propagation\:** Process the input sequence and calculate hidden states and outputs.
3. **Calculate loss\:** Compare predicted outputs with actual target values.
4. **Backward propagation\:** Propagate gradients backward from the last time step to the first.
5. **Calculate gradients\:** Calculate gradients for all shared weights and biases.
6. **Update parameters\:** Update weights using an optimization algorithm such as SGD or Adam.

---

## 4. Mathematical Derivation of Backpropagation in RNN

This is the most important part of understanding BPTT.

Let's consider a simple RNN with three time steps.

### Step 1: Forward propagation

The hidden state equation is\:

$$
h_t=\tanh(W_{xh}x_t+W_{hh}h_{t-1}+b_h)
$$

The output equation is\:

$$
\hat y_t=softmax(W_{hy}h_t+b_y)
$$

Here, $\hat y_t$ represents the predicted output.

For each time step\:

$$
h_1=\tanh(W_{xh}x_1+W_{hh}h_0+b_h)
$$

$$
h_2=\tanh(W_{xh}x_2+W_{hh}h_1+b_h)
$$

$$
h_3=\tanh(W_{xh}x_3+W_{hh}h_2+b_h)
$$

Notice that the same weight matrices are used at every time step.

### Step 2: Calculate the loss

Suppose the RNN produces three predictions.

The total loss can be calculated by adding the losses from all time steps\:

$$
L=L_1+L_2+L_3
$$

More generally\:

$$
L=\sum_{t=1}^{T}L_t
$$

For classification problems, categorical cross-entropy is commonly used.

$$
L_t=-\sum_i y_{t,i}\log(\hat y_{t,i})
$$

Where\:

- $y_{t,i}$ \= Actual target probability.
- $\hat y_{t,i}$ \= Predicted probability.

### Step 3: Backpropagation from output layer

First, calculate the gradient of the loss with respect to the output weights.

For softmax with cross-entropy\:

$$
\frac{\partial L_t}{\partial z_t}
=\hat y_t-y_t
$$

Where\:

$$
z_t=W_{hy}h_t+b_y
$$

The gradient with respect to the output weights is\:

$$
\frac{\partial L_t}{\partial W_{hy}}
=(\hat y_t-y_t)h_t^T
$$

The gradient with respect to the hidden state is\:

$$
\frac{\partial L_t}{\partial h_t}
=W_{hy}^T(\hat y_t-y_t)
$$

This gradient tells us how the hidden state contributed to the output error.

### Step 4: Backpropagation through the hidden layer

This is the most important difference between ANN and RNN backpropagation.

In an RNN, a hidden state receives gradients from two sources\:

1. The output at the current time step.
2. The next hidden state through the recurrent connection.

Therefore, the gradient of the hidden state is\:

$$
\delta_t=
\left(
W_{hy}^T(\hat y_t-y_t)
+
W_{hh}^T\delta_{t+1}
\right)
\odot f'(a_t)
$$

Where\:

- $\delta_t$ \= Error gradient at hidden layer at time $t$\.
- $W_{hy}$ \= Hidden-to-output weights.
- $W_{hh}$ \= Recurrent weights.
- $\delta_{t+1}$ \= Error gradient from the next time step.
- $f'(a_t)$ \= Derivative of hidden activation function.
- $\odot$ \= Element-wise multiplication.

For tanh activation\:

$$
f'(a_t)=1-h_t^2
$$

Therefore\:

$$
\boxed{
\delta_t=
\left(
W_{hy}^T(\hat y_t-y_t)
+
W_{hh}^T\delta_{t+1}
\right)
\odot(1-h_t^2)
}
$$

This equation is the central equation of BPTT for a simple tanh RNN.

**Important\:** The gradient from the next time step is added to the current output gradient. This is how RNNs learn temporal dependencies.

### Step 5: Calculate gradients of weights

After calculating the hidden-state gradients, we calculate gradients for the shared weights.

**A. Gradient for input-to-hidden weights**

$$
\frac{\partial L}{\partial W_{xh}}
=\sum_{t=1}^{T}\delta_t x_t^T
$$

**B. Gradient for hidden-to-hidden weights**

$$
\frac{\partial L}{\partial W_{hh}}
=\sum_{t=1}^{T}\delta_t h_{t-1}^T
$$

**C. Gradient for hidden-to-output weights**

$$
\frac{\partial L}{\partial W_{hy}}
=\sum_{t=1}^{T}(\hat y_t-y_t)h_t^T
$$

**D. Gradient for hidden bias**

$$
\frac{\partial L}{\partial b_h}
=\sum_{t=1}^{T}\delta_t
$$

**E. Gradient for output bias**

$$
\frac{\partial L}{\partial b_y}
=\sum_{t=1}^{T}(\hat y_t-y_t)
$$

Notice that the gradients are summed over all time steps because the same weights are shared throughout the sequence.

### Step 6: Update weights and biases

After calculating gradients, the optimizer updates the parameters.

Using Gradient Descent\:

$$
W_{new}=W_{old}-\eta\frac{\partial L}{\partial W}
$$

Where\:

- $W_{new}$ \= Updated weight.
- $W_{old}$ \= Previous weight.
- $\eta$ \= Learning rate.
- $\frac{\partial L}{\partial W}$ \= Gradient of loss with respect to weight.

The same process is performed for all weights and biases.

---

## 5. Complete BPTT Working Flow
The complete process can be summarized as follows\:

**Input sequence**

$x_1,x_2,x_3,\ldots,x_T$

**Forward propagation**

Calculate hidden states $h_1,h_2,\ldots,h_T$

**Generate predictions**

$\hat y_1,\hat y_2,\ldots,\hat y_T$

**Calculate total loss**

$L=\sum_{t=1}^{T}L_t$

**Backward propagation (BPTT)**

Propagate gradients from $T$ to $1$

**Calculate gradients**

$\frac{\partial L}{\partial W_{xh}}, \frac{\partial L}{\partial W_{hh}}, \frac{\partial L}{\partial W_{hy}}$

**Update weights and biases**

Using SGD, Adam, etc.

**Repeat until the model converges**

---

## 6. Problems in Backpropagation Through Time

BPTT has two major problems\:

1. Vanishing gradients.
2. Exploding gradients.

These problems occur because gradients are repeatedly propagated through many time steps.

### A. Vanishing Gradient Problem

The vanishing gradient problem occurs when gradients become extremely small while propagating backward through many time steps.

As a result, earlier time steps receive very small gradient updates.

**Why does it happen?**

Consider the derivative of tanh\:

$$
f'(a_t)=1-h_t^2
$$

Its value is between 0 and 1.

During backpropagation, gradients are repeatedly multiplied by activation derivatives and recurrent weight matrices.

A simplified expression is\:

$$
\frac{\partial h_T}{\partial h_1}
=
\prod_{t=2}^{T}
\left[
W_{hh}^T
\operatorname{diag}(f'(a_t))
\right]
$$

If the repeated multiplications have an effective magnitude smaller than 1, the gradient may approach zero.

**Effects\:**

- The network struggles to learn long-term dependencies.
- Earlier time steps receive almost no updates.
- Training becomes difficult.
- The network mainly learns short-term patterns.

**Solutions\:**

- Use LSTM networks.
- Use GRU networks.
- Apply proper weight initialization.
- Use suitable activation functions.
- Use architectures that provide better gradient flow.

### B. Exploding Gradient Problem

The exploding gradient problem occurs when gradients become extremely large during backpropagation through time.

This generally happens when repeated multiplication by recurrent weights and activation derivatives produces a very large gradient.

**Effects\:**

- Very large weight updates.
- Unstable training.
- Loss may become extremely large.
- Model parameters may become NaN.
- Training may fail to converge.

**Solutions\:**

1. Gradient clipping.
2. Proper weight initialization.
3. Suitable learning rate.
4. LSTM or GRU architectures where appropriate.

**Gradient clipping\:**

Gradient clipping restricts the gradient magnitude to a predefined threshold.

For example\:

$$
g_{new}=
\begin{cases}
g & \text{if } ||g||\leq c\\
\frac{c}{||g||}g & \text{if } ||g||>c
\end{cases}
$$

Where\:

- $g$ \= Original gradient.
- $c$ \= Maximum allowed gradient norm.
- $g_{new}$ \= Clipped gradient.

It prevents extremely large gradient updates.

### Vanishing vs Exploding Gradient

| Vanishing Gradient | Exploding Gradient |
|--------|--------|
| Gradients become very small. | Gradients become very large. |
| Learning becomes very slow. | Training becomes unstable. |
| Cannot learn long-term dependencies effectively. | Weight updates become excessively large. |
| Often associated with repeated multiplication by small factors. | Often associated with repeated multiplication by large factors. |
| LSTM, GRU and better initialization help. | Gradient clipping helps. |

---

## 7. Types of BPTT

There are two commonly discussed approaches to Backpropagation Through Time.

### 1. Standard BPTT

Standard BPTT propagates gradients through the entire input sequence.

For a sequence of length $T$, the network unfolds all $T$ time steps.

**Advantages\:**

- Considers the entire sequence.
- Can learn long-term temporal dependencies.
- Calculates gradients across all time steps.

**Disadvantages\:**

- Requires more memory.
- Computationally expensive for long sequences.
- More exposed to vanishing and exploding gradients.

### 2. Truncated Backpropagation Through Time (TBPTT)

Truncated BPTT is a modified version of BPTT where gradients are propagated backward only for a fixed number of time steps instead of the entire sequence.

For example, suppose the sequence contains 100 time steps.

Instead of propagating gradients through all 100 steps, we may propagate through only the most recent 10 steps at a time.

**Advantages\:**

- Requires less memory.
- Faster training for long sequences.
- Reduces computational cost.
- Useful for streaming and continuous sequential data.

**Disadvantages\:**

- May fail to learn dependencies beyond the truncation window.
- Gradient calculation is an approximation of full BPTT.

### Standard BPTT vs Truncated BPTT

| Standard BPTT | Truncated BPTT |
|--------|--------|
| Backpropagates through the entire sequence. | Backpropagates through a limited number of time steps. |
| Higher memory requirement. | Lower memory requirement. |
| More computationally expensive for long sequences. | More computationally efficient. |
| Can capture longer-range gradient dependencies. | Limited by the truncation window. |
| Suitable for shorter sequences. | Useful for very long sequences. |

---

## 8. Python Implementation of BPTT Using NumPy

Let's implement a simple RNN and perform forward propagation and backpropagation manually.

This example uses\:

- NumPy.
- Tanh activation function.
- Mean Squared Error (MSE) loss.
- Gradient Descent.

```python

import numpy as np

# Input sequence (3 time steps, 1 feature)
X = np.array([[1.0], [0.5], [-0.2]])

# Actual target values
Y = np.array([[0.5], [0.3], [-0.1]])

# Initialize weights
np.random.seed(42)

Wxh = np.random.randn(2, 1) * 0.1
Whh = np.random.randn(2, 2) * 0.1
Why = np.random.randn(1, 2) * 0.1

bh = np.zeros((2, 1))
by = np.zeros((1, 1))

learning_rate = 0.01

# -------------------------
# FORWARD PROPAGATION
# -------------------------

h_prev = np.zeros((2, 1))

hidden_states = []
predictions = []
inputs = []

for t in range(len(X)):

    x = X[t].reshape(1, 1)

    # Hidden state
    a = Wxh @ x + Whh @ h_prev + bh
    h = np.tanh(a)

    # Output
    y_pred = Why @ h + by

    hidden_states.append(h)
    predictions.append(y_pred)
    inputs.append(x)

    h_prev = h

# Calculate loss
loss = 0

for t in range(len(Y)):
    target = Y[t].reshape(1, 1)
    loss += 0.5 * np.sum(
        (predictions[t] - target) ** 2
    )

print("Loss:", loss)

# -------------------------
# BACKPROPAGATION THROUGH TIME
# -------------------------

dWxh = np.zeros_like(Wxh)
dWhh = np.zeros_like(Whh)
dWhy = np.zeros_like(Why)

dbh = np.zeros_like(bh)
dby = np.zeros_like(by)

dh_next = np.zeros((2, 1))

# Backward through time
for t in reversed(range(len(X))):

    target = Y[t].reshape(1, 1)

    # Output gradient
    dy = predictions[t] - target

    dWhy += dy @ hidden_states[t].T
    dby += dy

    # Gradient from output
    dh = Why.T @ dy + dh_next

    # Tanh derivative
    da = dh * (1 - hidden_states[t] ** 2)

    # Gradients
    dWxh += da @ inputs[t].T

    h_prev = (
        hidden_states[t - 1]
        if t > 0 else np.zeros((2, 1))
    )

    dWhh += da @ h_prev.T
    dbh += da

    # Pass gradient to previous time step
    dh_next = Whh.T @ da

# -------------------------
# GRADIENT CLIPPING
# -------------------------

for grad in [dWxh, dWhh, dWhy, dbh, dby]:
    np.clip(grad, -5, 5, out=grad)

# -------------------------
# UPDATE WEIGHTS
# -------------------------

Wxh -= learning_rate * dWxh
Whh -= learning_rate * dWhh
Why -= learning_rate * dWhy

bh -= learning_rate * dbh
by -= learning_rate * dby

print("Weights updated successfully!")
```

### Understanding the code

| Code section | Purpose |
|--------|--------|
| Weight initialization | Initializes RNN parameters. |
| Forward propagation | Calculates hidden states and predictions. |
| Loss calculation | Measures prediction error. |
| Reverse loop | Processes time steps backward. |
| Gradient calculation | Calculates gradients of shared weights. |
| Gradient clipping | Prevents excessively large gradients. |
| Weight update | Updates parameters using gradient descent. |

**Important\:** This is a simplified many-to-many RNN implementation using linear outputs and MSE loss. It demonstrates the core BPTT algorithm rather than a production training pipeline.

---

## 9. BPTT in Keras / TensorFlow

In practical applications, we generally do not manually implement BPTT.

Deep learning frameworks such as TensorFlow and PyTorch automatically calculate gradients using automatic differentiation.

Example using Keras\:

```python

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

# Create RNN model
model = Sequential([
    SimpleRNN(
        64,
        activation="tanh",
        input_shape=(10, 5)
    ),
    Dense(1)
])

# Compile model
model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

# Display architecture
model.summary()

# Dummy sequential data
X = tf.random.normal((100, 10, 5))
Y = tf.random.normal((100, 1))

# Train model
model.fit(
    X,
    Y,
    epochs=20,
    batch_size=16
)
```

### How BPTT works internally in Keras

1. The RNN receives sequential input.
2. It calculates hidden states for each time step.
3. The output layer generates predictions.
4. The loss function calculates prediction errors.
5. TensorFlow's automatic differentiation calculates gradients through the unfolded RNN computation.
6. Adam updates the weights.

Thus, BPTT is performed automatically during model training.

---

## 10. Applications of BPTT in RNN

BPTT is used in many sequential learning applications.

| Application | How RNN learns |
|--------|--------|
| Language modeling | Predicts the next word in a sequence. |
| Text generation | Learns patterns from previous words. |
| Time-series forecasting | Predicts future values using historical data. |
| Speech recognition | Learns temporal patterns in audio signals. |
| Sentiment analysis | Learns relationships between words in sentences. |
| Stock prediction | Learns patterns from historical price sequences. |
| Sequence classification | Classifies an entire sequence based on its features. |

---

## 11. Advantages and Disadvantages of BPTT

### Advantages

1. Allows RNNs to learn temporal dependencies.
2. Shares weights across different time steps.
3. Can learn patterns from sequential data.
4. Supports sequence-to-sequence learning.
5. Provides a systematic method for optimizing recurrent networks.

### Disadvantages

1. Computationally expensive for long sequences.
2. Requires considerable memory.
3. Suffers from vanishing gradient problems.
4. Can suffer from exploding gradients.
5. Standard BPTT can be slow for very long sequences.
6. Long-term dependencies can be difficult to learn.

---

## 12. Difference Between Backpropagation and BPTT

| Backpropagation (ANN) | BPTT (RNN) |
|--------|--------|
| Used in feedforward neural networks. | Used in recurrent neural networks. |
| Error propagates backward through layers. | Error propagates backward through time steps. |
| Does not generally involve recurrent connections. | Handles recurrent connections. |
| Processes independent forward layers. | Handles sequential hidden states. |
| Weights are updated based on layer gradients. | Shared weights are updated using gradients accumulated across time. |
| No temporal dependency is inherently modeled. | Learns temporal dependencies. |

---

## 13. Important Points to Remember for Exams

## BPTT Quick Revision

- **Full form\:** Backpropagation Through Time.
- **Purpose\:** Training Recurrent Neural Networks.
- **Main concept\:** Unfolding an RNN across time steps and propagating errors backward.
- **Forward direction\:** $1\rightarrow T$\.
- **Backward direction\:** $T\rightarrow 1$\.
- **Shared weights\:** Same weights are reused at every time step.
- **Total loss\:** $L=\sum_{t=1}^{T}L_t$\.
- **Major problems\:** Vanishing and exploding gradients.
- **Vanishing gradient solution\:** LSTM, GRU and better gradient flow.
- **Exploding gradient solution\:** Gradient clipping.
- **Types\:** Standard BPTT and Truncated BPTT.
- **Optimizers\:** SGD, RMSprop and Adam.

## 14. Important Exam Questions

These are useful questions to prepare from this topic.

1. What is Backpropagation Through Time (BPTT)? Explain its working mechanism with a suitable diagram.
2. Explain the mathematical derivation of backpropagation in RNN.
3. Differentiate between normal backpropagation and BPTT.
4. Explain the vanishing gradient and exploding gradient problems in RNN.
5. What is Truncated BPTT? Explain its advantages and disadvantages.
6. Explain how weights and biases are updated during RNN backpropagation.
7. Why are LSTM and GRU preferred over simple RNN for learning long-term dependencies?

---

## Final conceptual understanding

The most important thing to understand is that **RNN backpropagation is not fundamentally a completely different learning algorithm from ordinary backpropagation.**

It is ordinary backpropagation applied to an RNN that has been unfolded across time.

The key difference is that an RNN's hidden state at one time step influences the hidden state at the next time step. Therefore, when calculating gradients, errors must travel backward through these recurrent connections.

**Remember this relationship\:**

$$
\boxed{\text{RNN Training}=\text{Forward Propagation}+\text{BPTT}+\text{Weight Update}}
$$

Understanding this concept is essential before studying LSTM and GRU backpropagation, because both architectures build on the same fundamental idea of propagating gradients through time.

![Developers: Exploring different types of neural networks | Qualcomm](https://images.openai.com/static-rsc-4/JTeMWQXB-y-6fGMeXvJsCovSX8YyUNvSBuJOo5ZMR86Hy4DfStHi5-L0HpiJIC01-gmKcb2agHteIywcsiSZ3-q9eSwi25ZosUo6Gun0b3ig-N2VFuNFSc62EsT8vnppZCpVUFwtSUtgfjr_PR5YQeAJnO7wcqP7WqUvsdA2Qq3TuV9HQhrdj8UuBy3_gXLP?purpose=fullsize)

![MIT 6.S191: Recurrent Neural Networks | Lee's Blog](https://images.openai.com/static-rsc-4/cm6XGe6rWaCE81GuiU6pGeIWnnf704aN9koiq5eDZyMMfbQLdK5ElTRgx1ALmtVm9uZYkiGMwQednssq0FfMnQqMeFJYTGK2_yhFwHijMYipSjKCUnRUQOdXL_FhHHSHMYGTHnaRSISLlMl-i7Ho-Ie4OXskjDD4WiSR5-CNaiRY8OIJit-zUPlGcotiGETG?purpose=fullsize)

![The Power of Recurrent Neural Networks: A Fun Introduction | by Mohit Mishra | Medium](https://images.openai.com/static-rsc-4/pMCkihRrYdQH5uzKHapVspG9c8efDqo0PGC3csF-qsLbRsw12hQF2_Ye_tAGXY4ueWDC4R5VYIPS2T0_q4bWfDgHB_s-0KsobPPPEfpjOIl0sxcz4pelL_RBxLPT_RNLQPN8x2rF8owbsv-Ce4dYhO767BUzm_-ncs7sJp13XczZ6Oxdd1cmoV7tyaZtpivY?purpose=fullsize)

![Recurrent Neural Network (RNN). A recurrent neural network (RNN) is a… | by Farheenshaukat | Medium](https://images.openai.com/static-rsc-4/w48ryXkOrx_6HeNlPRvGcBC1XgszbyFn1HnMA2vlMLxE6v2fjM5brBEHBb9z6Y_TeYt58Yj6CsTlNQSnNKIhOx4NhuJxX7DoFC9VHnmEb27074AU-o8f6j-Bvw7LTmwnPZuM6jp4jlP-etNVql5VL1SrgoD7YjuTwmNZoMEtlb2gG-ZNRreFcjpXUfhuPxkj?purpose=fullsize)

![Understand Recurrent Neural Networks (RNNs) and Long Short-Term Memory (LSTM) | by Mahdi Hammi | Medium](https://images.openai.com/static-rsc-4/ZCpEEP0_Mgnfv8I7mhcnppL5-J-ubPItViyEhBH4hxaCV_3ezWs2VajBiEmRXHbhhGANoWKJWTkf-p0bJxLQzLG6Q_KrlodkJXcek9BSBFqVExbQN3N-mzMxVexTH8l_oLLZMHNCnuCAIybY9ScdFTCxJFXTAvp7cYAuu-MJUYRS2OHszYAUYhsteuipkpzU?purpose=fullsize)

![\[CS231n\] 10강. Recurrent Neural Networks (RNN)](https://images.openai.com/static-rsc-4/i8VLHihCz0TuzaQm32Rym0VQ8l8fN1xxRePR7dHlUv8p8_G5qHk3nJAbWCnf5QmDhhSdQOASoZuQyMyCQuMjZebpWgClSseFAbRYQqEL-lki1QHv7lBSpHoll-Ty2x_64s_W3OlEB5PMsX5pL1oMJd5fjLYOHc4Ny7rf_OpW65QuONFdNrJDXt030I6Vj-kf?purpose=fullsize)

![Review: Recurrent Neural Network. Introduction to Recurrent Neural… | by Trọng Lâm | Medium](https://images.openai.com/static-rsc-4/cd3bJCAQSHjaBYepRiNCyvFvbiP47HoPaSp-jYCHUd4wF_gE5V6Z49YU8nV2nsNdNt37i9TDknxc636i2w9758SpdLp0_Ah8udKXn4FCOZK9uctADq-sQ2C-7WymYMRh2LbpgO4_jzy6cuVqSSWOHy1o98PAv_LBl5qGoeps2zvBeaNoQKDvIRCOD4xGanNn?purpose=fullsize)

---
Powered by [AI Exporter](https://saveai.net)