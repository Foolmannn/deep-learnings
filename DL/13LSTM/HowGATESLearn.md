

# How LSTM Gates Learn What to Remember, Forget, and Output

This is one of the most important concepts for understanding LSTM deeply. You are essentially asking two questions\:

1. **How do the neural networks inside the gates learn their weights and biases?**
2. **How does an LSTM decide which information is important, and how does it actually remove or add that information?**

The interesting thing is that an LSTM does not have predefined rules telling it what is important. It **learns what information is useful from training data and the errors it makes during prediction.**

Let's understand this from the neural network level.

## 1. First, understand what is inside an LSTM gate

Each LSTM gate is essentially a small neural network.

For example, consider the forget gate\:

$$
f_t=\sigma(W_f[h_{t-1},x_t]+b_f)
$$

This equation is very similar to a normal neural network neuron\:

$$
y=\sigma(WX+b)
$$

Here\:

| LSTM term | Meaning |
|--------|--------|
| $x_t$ | Current input |
| $h_{t-1}$ | Previous hidden state |
| $[h_{t-1},x_t]$ | Concatenated input |
| $W_f$ | Trainable weight matrix |
| $b_f$ | Trainable bias |
| $\sigma$ | Sigmoid activation |
| $f_t$ | Forget gate output |

The important point is that **the weights and biases inside all three gates are trainable parameters.**

They are initially assigned values, usually using suitable random initialization, and gradually updated through backpropagation.

![](../images/lstm/cellstate.jpg)

## 2. How do the gates learn their weights and biases?

LSTM learns its gate parameters through the normal deep learning training process\:

1. Weight initialization.
2. Forward propagation.
3. Prediction.
4. Loss calculation.
5. Backpropagation Through Time (BPTT).
6. Weight and bias updates using an optimizer.

Let's go through each step.

### Step 1: Weight initialization

Suppose we have an LSTM with\:

- 3 input features.
- 2 hidden units.

The current input has shape\:

$$
x_t=(1,3)
$$

The previous hidden state has shape\:

$$
h_{t-1}=(1,2)
$$

They are concatenated\:

$$
z_t=[h_{t-1},x_t]
$$

Therefore\:

$$
z_t=(1,5)
$$

Each gate has its own weights and biases.

For the forget gate\:

$$
W_f \in \mathbb{R}^{2\times5}
$$

$$
b_f \in \mathbb{R}^{2}
$$

Similarly, the input and output gates have their own weight matrices and biases.

The candidate cell-state calculation also has its own weights and bias.

Thus, a standard LSTM cell has four sets of trainable transformations\:

- Forget gate parameters.
- Input gate parameters.
- Candidate cell-state parameters.
- Output gate parameters.

Initially, these parameters are initialized, not yet trained.

### Step 2: Forward propagation

During forward propagation, each gate processes its inputs using its current weights and biases.

For example\:

$$
f_t=\sigma(W_fz_t+b_f)
$$

Suppose the forget gate produces\:

$$
f_t=[0.9,\ 0.2]
$$

This means\:

- First memory component: Retain 90%.
- Second memory component: Retain 20%.

Notice that the gate produces different values for different memory components.

### Step 3: Prediction and loss calculation

The LSTM processes the input sequence and generates an output.

Suppose the task is next-word prediction.

Input\:

*"I am studying deep..."*

Expected output\:

*"learning"*

But the model predicts\:

*"network"*

The loss function measures the difference between the predicted output and the expected output.

For classification, a common loss is cross-entropy.

$$
L=-\sum_i y_i\log(\hat y_i)
$$

Where\:

- $y_i$ \= Actual target.
- $\hat y_i$ \= Predicted probability.

A higher loss indicates a worse prediction.

### Step 4: Backpropagation Through Time (BPTT)

Now comes the most important part.

The loss is propagated backward through the network to calculate how much each trainable parameter contributed to the prediction error.

This includes\:

- Forget gate weights and biases.
- Input gate weights and biases.
- Candidate-state weights and biases.
- Output gate weights and biases.

The gradients indicate how changing each parameter would affect the loss.

For a parameter $W_f$\:

$$
\frac{\partial L}{\partial W_f}
$$

This represents the gradient of the loss with respect to the forget gate weights.

The optimizer uses these gradients to update the parameters.

### Step 5: Weight and bias updates

Using gradient descent, the update rule is\:

$$
\boxed{W_f^{new}=W_f^{old}-\eta\frac{\partial L}{\partial W_f}}
$$

Similarly, for the bias\:

$$
\boxed{b_f^{new}=b_f^{old}-\eta\frac{\partial L}{\partial b_f}}
$$

Where\:

- $\eta$ \= Learning rate.
- $W_f^{old}$ \= Previous weight.
- $W_f^{new}$ \= Updated weight.
- $b_f^{old}$ \= Previous bias.
- $b_f^{new}$ \= Updated bias.

The same principle applies to all other gate parameters.

In practice, optimizers such as Adam are commonly used instead of basic gradient descent.
![](../images/lstm/learning_lstm.jpg)

**Important\:** The gate does not learn a fixed rule such as "forget the word yesterday." It learns weights that produce useful gate values depending on the current input and previous hidden state.

---

## 3. How does the LSTM know what information is important?

This is the most interesting part.

Imagine we are training an LSTM to predict the next word in a sentence.

Consider\:

\*"I grew up in Nepal. I speak fluent Nepali. I can communicate in \_\_\_\_."\*

To predict the missing word, the model needs to retain information about the language mentioned earlier.

But how does it learn that information about Nepali is important while information about the earlier location may be less important?

It learns through **repeated prediction errors and weight updates**\.

Let's understand the process.

### Situation A: The LSTM forgets useful information

Suppose the network forgets the information about the language too early.

As a result, it predicts the wrong word.

The loss function produces a large error.

During backpropagation, the gradients flow backward through the LSTM, including its cell-state and gate computations.

The optimizer adjusts the gate parameters so that, for similar input contexts in future training examples, the forget gate is more likely to retain useful information.

### Situation B: The LSTM remembers unnecessary information

Suppose the network retains too much irrelevant information.

This may negatively affect its prediction.

The resulting loss provides feedback through backpropagation.

The optimizer can adjust the gate parameters so that the network learns to suppress similar irrelevant information in future examples.

### Situation C: The LSTM adds useful information

Suppose a new word provides important context.

The network needs to store that information in its cell state.

If storing this information improves future predictions, the training gradients can encourage the input gate and candidate-state network to produce suitable values.

### The learning process

**Training sequence**

Input data is processed by the LSTM

**Gate decisions**

Forget, retain, add and expose information

**Prediction**

The network produces an output

**Loss calculation**

Compare prediction with the actual target

**Backpropagation through time**

Calculate gradients for all trainable gate parameters

**Update weights and biases**

Improve future gate decisions

Repeat over many training examples

Eventually, the network learns patterns that help it determine what information should be retained, added, or exposed.

**Important distinction\:** The gates do not directly compare information against a human-defined importance score. Their decisions are learned indirectly because useful memory operations tend to reduce the training loss.

---

## 4. How does the Forget Gate actually remove information?

Let's look at the actual mathematical operation.

The forget gate calculates\:

$$
f_t=\sigma(W_f[h_{t-1},x_t]+b_f)
$$

Its output is multiplied element-wise by the previous cell state\:

$$
C_{\text{retained}}=f_t\odot C_{t-1}
$$

Suppose the previous cell state is\:

$$
C_{t-1}=[0.8,\ 0.6,\ 0.9,\ 0.4]
$$

And the forget gate produces\:

$$
f_t=[1.0,\ 0.0,\ 0.5,\ 0.2]
$$

Now perform element-wise multiplication.

**Previous cell state**

**Forget gate output**

---

**Multiplication**

Resulting retained cell-state values

Mathematically\:

$$
C_{\text{retained}}=
[0.8(1.0),0.6(0),0.9(0.5),0.4(0.2)]
$$

$$
\boxed{C_{\text{retained}}=[0.8,0,0.45,0.08]}
$$

Interpretation\:

| Previous value | Gate value | Result | Meaning |
|--------|--------|--------|--------|
| 0.8 | 1.0 | 0.8 | Fully retained |
| 0.6 | 0.0 | 0.0 | Completely removed |
| 0.9 | 0.5 | 0.45 | Partially retained |
| 0.4 | 0.2 | 0.08 | Mostly removed |

**So, how does removal happen?**

It happens through element-wise multiplication.

The sigmoid gate generates values between 0 and 1, and these values scale the previous cell-state components.

- Multiplication by 1 keeps the value unchanged.
- Multiplication by 0 removes the value.
- Multiplication by a value between 0 and 1 reduces the value.

In actual LSTM networks, gate outputs are usually continuous rather than exactly 0 or 1.

---

## 5. How does the Input Gate actually add information?

The input gate works similarly, but instead of controlling old information, it controls new candidate information.

It has two components.

**First: Input Gate**

$$
i_t=\sigma(W_i[h_{t-1},x_t]+b_i)
$$

**Second: Candidate Cell State**

$$
\tilde C_t=\tanh(W_c[h_{t-1},x_t]+b_c)
$$

The input gate decides how much of the candidate information should be added.

$$
C_{\text{new}}=i_t\odot\tilde C_t
$$

### Numerical example

Suppose\:

$$
i_t=[0.9,\ 0.2,\ 0.8,\ 0.5]
$$

And the candidate cell state is\:

$$
\tilde C_t=[0.7,\ 0.8,\ -0.5,\ 0.6]
$$

Perform element-wise multiplication\:

$$
C_{\text{new}}=
[0.9(0.7),0.2(0.8),0.8(-0.5),0.5(0.6)]
$$

Therefore\:

$$
\boxed{C_{\text{new}}=[0.63,0.16,-0.4,0.3]}
$$

Interpretation\:

| Input gate | Candidate value | Added value |
|--------|--------|--------|
| 0.9 | 0.7 | 0.63 |
| 0.2 | 0.8 | 0.16 |
| 0.8 | \-0.5 | \-0.40 |
| 0.5 | 0.6 | 0.30 |

Notice that the third candidate value is negative.

This is possible because the candidate state uses tanh, whose output ranges from -1 to +1.

The input gate controls the magnitude of the information being added, while the candidate state determines its signed value.

### Final cell-state update

Now combine the retained old information and new information\:

$$
C_t=f_t\odot C_{t-1}+i_t\odot\tilde C_t
$$

Using our examples\:

$$
C_{\text{retained}}=[0.8,0,0.45,0.08]
$$

$$
C_{\text{new}}=[0.63,0.16,-0.4,0.3]
$$

Therefore\:

$$
C_t=[0.8+0.63,\ 0+0.16,\ 0.45-0.4,\ 0.08+0.3]
$$

$$
\boxed{C_t=[1.43,\ 0.16,\ 0.05,\ 0.38]}
$$

![](../images/lstm/gates.jpg)


This is how an LSTM simultaneously removes old information and adds new information.

---

## 6. How does the Output Gate select information?

The output gate does not modify the cell state. It decides what information from the cell state should be exposed as the hidden state.

First\:

$$
o_t=\sigma(W_o[h_{t-1},x_t]+b_o)
$$

Then\:

$$
h_t=o_t\odot\tanh(C_t)
$$

Suppose\:

$$
C_t=[1.43,0.16,0.05,0.38]
$$

The tanh operation transforms these values\:

$$
\tanh(C_t)\approx[0.89,0.16,0.05,0.36]
$$

Suppose the output gate produces\:

$$
o_t=[0.9,0.2,0.8,0.5]
$$

Then\:

$$
h_t=o_t\odot\tanh(C_t)
$$

$$
h_t\approx[0.801,0.032,0.04,0.18]
$$

This becomes the current hidden state.

The hidden state is passed to the next LSTM time step and can also be used by subsequent layers or the final prediction layer.

**Remember\:** Cell state stores information, whereas hidden state exposes a controlled representation of that information.

---

## 7. An important question: How do weights learn which gate should open or close?

Let's look at the actual learning mechanism at a deeper level.

Consider the forget gate\:

$$
f_t=\sigma(W_fz_t+b_f)
$$

The network needs to learn appropriate values of $W_f$ and $b_f$\.

The forget gate affects the cell state\:

$$
C_t=f_t\odot C_{t-1}+\cdots
$$

And the cell state affects future hidden states and predictions.

Therefore, changing the forget gate can change the final prediction.

During backpropagation, the loss gradient travels backward through this computational path.

For example, the gradient of the current cell state with respect to the forget gate is\:

$$
\frac{\partial C_t}{\partial f_t}=C_{t-1}
$$

This tells us how changing the forget gate affects the updated cell state.

The gradient then travels through the sigmoid function and the weight multiplication.

For the forget gate weights\:

$$
\frac{\partial L}{\partial W_f}
=
\frac{\partial L}{\partial f_t}
\frac{\partial f_t}{\partial W_f}
$$

Using the chain rule\:

$$
\frac{\partial f_t}{\partial W_f}
=
f_t(1-f_t)z_t^T
$$

For a single time step, the gradient contribution is therefore\:

$$
\boxed{
\frac{\partial L}{\partial W_f}
=
\left(
\frac{\partial L}{\partial f_t}
\odot f_t(1-f_t)
\right)z_t^T
}
$$

In a complete LSTM trained across multiple time steps, gradients also include contributions from future and subsequent computations.

The optimizer updates the weights based on these accumulated gradients.

This is how the gate learns to produce better decisions.

---

## 8. Try understanding the learning process interactively

Here is a small example showing how forget-gate values affect memory retention.

**Experiment: Forget Gate**

Change the forget-gate output and observe how much previous memory remains.

**Previous cell-state value**

*（可调节滑块：范围 0 – 1，步长 0.05）*

**Forget-gate output**

*（可调节滑块：范围 0 – 1，步长 0.05）*

---

Remaining memory

[Reset experiment]

This experiment illustrates the mathematical operation, not the actual training process. In a real LSTM, the gate value is calculated by its learned neural network rather than manually selected.

---

## 9. Final understanding: What exactly is learned and what is calculated?

This distinction is extremely important.

| Element | Learned or calculated? | How? |
|--------|--------|--------|
| Forget gate weights | Learned | Backpropagation and optimizer |
| Forget gate bias | Learned | Backpropagation and optimizer |
| Input gate weights | Learned | Backpropagation and optimizer |
| Candidate-state weights | Learned | Backpropagation and optimizer |
| Output gate weights | Learned | Backpropagation and optimizer |
| Gate values | Calculated | Sigmoid applied to current inputs |
| Candidate state | Calculated | Tanh applied to current inputs |
| Updated cell state | Calculated | Multiplication and addition |
| Hidden state | Calculated | Output gate and tanh |

### The complete picture

![](../images/lstm/completelstm.jpg)

There are two different processes happening\:

**During forward propagation\:**

- Neural networks inside the gates calculate gate values.
- Gate values control information flow.
- Cell state gets updated.
- Hidden state is generated.
- The model makes predictions.

**During backward propagation\:**

- Prediction error is calculated.
- Gradients are propagated backward through time.
- Gate weights and biases are updated.
- The model gradually learns better information-control behaviour.

### Five points to remember for your exam

1. Every LSTM gate contains trainable neural network parameters (weights and biases).
2. These parameters are learned using Backpropagation Through Time and an optimizer.
3. The sigmoid activation produces gate values between 0 and 1.
4. Element-wise multiplication controls how much information is retained, added, or exposed.
5. The model learns which information is useful indirectly by minimizing prediction error over training examples.

**The biggest takeaway\:** LSTM does not inherently understand what is important. It learns parameter values that make its memory-management decisions useful for the task it is trained to perform.

