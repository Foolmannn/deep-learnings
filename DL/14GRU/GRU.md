

# Gated Recurrent Unit (GRU) in Deep Learning — Detailed Study Notes

## 1. Introduction to GRU

**Gated Recurrent Unit (GRU)** is a type of Recurrent Neural Network (RNN) architecture designed to solve the problems of traditional RNNs, particularly\:

- Vanishing gradient problem.
- Difficulty learning long-term dependencies.
- Difficulty retaining important information over long sequences.
- Computational inefficiency of traditional recurrent architectures.

GRU was introduced by **Kyunghyun Cho et al. in 2014** as part of an encoder-decoder framework for statistical machine translation.

GRU is a type of gated RNN, similar to LSTM (Long Short-Term Memory), but with a simpler architecture.

The main idea behind GRU is\:

> Instead of allowing information to flow through every time step without control, GRU uses gates to decide what information should be retained, what should be discarded, and what new information should be added.

### Why do we need GRU?

Consider the following sentence\:

*"John was born in Nepal. He grew up there and completed his education. After several years, he moved to Denmark. He now works as a software engineer."*

Suppose we want an RNN to understand what "there" refers to.

It needs to retain the information that John was born in Nepal, even after processing several other words.

A traditional RNN may struggle to preserve this information over many time steps.

GRU addresses this problem using gates that regulate information flow.

## 2. GRU Architecture

GRU has two main gates\:

1. **Update Gate ($z_t$\)**
2. **Reset Gate ($r_t$\)**

Unlike LSTM, GRU does not maintain a separate cell state. It uses only the hidden state to carry information across time steps.
![](../images/rnn/GRU.jpg)

### Components of GRU

| Component | Purpose |
|--------|--------|
| Input $x_t$ | Current input at time step $t$ |
| Previous hidden state $h_{t-1}$ | Information from previous time step |
| Reset gate $r_t$ | Controls how much past information is used to generate new candidate information |
| Update gate $z_t$ | Controls how much previous information is retained versus replaced |
| Candidate state $\tilde{h}_t$ | Newly generated candidate information |
| Hidden state $h_t$ | Final information passed to the next time step |

Let's understand each component mathematically and intuitively.

---

## 3. Reset Gate ($r_t$\)

The reset gate determines **how much of the previous hidden state should be considered when generating new candidate information**\.

It helps GRU forget irrelevant historical information.

### Mathematical equation

$$
r_t = \sigma(W_r x_t + U_r h_{t-1}+b_r)
$$

Where\:

- $r_t$ \= Reset gate output.
- $x_t$ \= Current input.
- $h_{t-1}$ \= Previous hidden state.
- $W_r$ \= Input-to-reset-gate weights.
- $U_r$ \= Hidden-to-reset-gate weights.
- $b_r$ \= Bias.
- $\sigma$ \= Sigmoid activation function.

The sigmoid function is\:

$$
\sigma(x)=\frac{1}{1+e^{-x}}
$$

Its output ranges between 0 and 1.

### How does it work?

Suppose the reset gate produces\:

$$
r_t = 0.1
$$

This means the previous hidden-state information is largely suppressed when generating the candidate state.

If\:

$$
r_t = 0.9
$$

Most of the previous hidden-state information is available for generating the candidate state.

**Important\:** The reset gate does not directly delete information from the hidden state. It controls how much previous information contributes to the candidate state.

### Example

Consider a language model processing\:

*"I was born in Nepal. Today, the weather is..."*

When processing a new topic, some old contextual information may be less relevant.

The reset gate can reduce the influence of irrelevant historical information when constructing the new candidate state.

---

## 4. Candidate Hidden State ($\tilde{h}_t$\)

The candidate hidden state represents the new information that GRU proposes to incorporate into its current memory.

It is generated using\:

- Current input.
- Previous hidden state, controlled by the reset gate.

### Mathematical equation

$$
\boxed{
\tilde{h}_t =
\tanh(W_hx_t+U_h(r_t\odot h_{t-1})+b_h)
}
$$

Where\:

- $\tilde{h}_t$ \= Candidate hidden state.
- $W_h$ \= Input-to-candidate weights.
- $U_h$ \= Hidden-to-candidate weights.
- $r_t$ \= Reset gate.
- $\odot$ \= Element-wise multiplication.
- $\tanh$ \= Hyperbolic tangent activation.

The tanh function is\:

$$
\tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}}
$$

Its output ranges between -1 and +1.

### Why element-wise multiplication?

$$
r_t\odot h_{t-1}
$$

It allows GRU to selectively control individual dimensions of the previous hidden state.

For example\:

$$
h_{t-1}=[0.8,0.5,0.9]
$$

$$
r_t=[0.1,0.9,0.2]
$$

Then\:

$$
r_t\odot h_{t-1}
=[0.08,0.45,0.18]
$$

Here, the first and third dimensions are suppressed more than the second.

The candidate state is then calculated using this filtered historical information.

---

## 5. Update Gate ($z_t$\)

The update gate determines **how much of the previous hidden state should be retained and how much new candidate information should be incorporated**\.

It is one of the most important components of GRU.

### Mathematical equation

$$
\boxed{
z_t=\sigma(W_zx_t+U_zh_{t-1}+b_z)
}
$$

Where\:

- $z_t$ \= Update gate.
- $W_z$ \= Input-to-update-gate weights.
- $U_z$ \= Hidden-to-update-gate weights.
- $b_z$ \= Bias.

The sigmoid function produces values between 0 and 1.

### How does it work?

Suppose\:

$$
z_t=0.1
$$

The model retains most of the previous hidden state and incorporates relatively little new candidate information.

If\:

$$
z_t=0.9
$$

The model incorporates most of the new candidate information and retains relatively little of the previous hidden state.

This is the convention used in the equations below. Some implementations use the opposite gate convention.

---

## 6. Final Hidden State Calculation

After calculating the reset gate, candidate state, and update gate, GRU calculates its final hidden state.

### Mathematical equation

$$
\boxed{
h_t=(1-z_t)\odot h_{t-1}
+z_t\odot\tilde{h}_t
}
$$

This is the final output of the GRU cell at time step $t$\.

It combines\:

1. Previous hidden state.
2. New candidate hidden state.

The update gate controls the balance between them.

### Understanding with a numerical example

Suppose\:

$$
h_{t-1}=0.8
$$

$$
\tilde{h}_t=0.4
$$

$$
z_t=0.25
$$

Then\:

$$
h_t=(1-0.25)(0.8)+(0.25)(0.4)
$$

$$
h_t=0.75(0.8)+0.25(0.4)
$$

$$
h_t=0.6+0.1
$$

$$
\boxed{h_t=0.7}
$$

The final hidden state is 0.7.

Notice that the model retained more previous information than new information.

### Two extreme cases

**Case 1: Update gate = 0**

$$
z_t=0
$$

$$
h_t=h_{t-1}
$$

The previous information is completely retained.

**Case 2: Update gate = 1**

$$
z_t=1
$$

$$
h_t=\tilde{h}_t
$$

The new candidate information completely replaces the previous hidden state.

This gives GRU flexibility in deciding how quickly its memory should change.

---

## 7. Complete GRU Working Process

Now let's connect all the components and understand how GRU processes sequential data.

At every time step, GRU performs the following operations\:
![](../images/gru/gru_working.jpg)

### Step-by-step process

**Step 1: Receive input**

GRU receives\:

$$
x_t,\quad h_{t-1}
$$

The current input and previous hidden state.

**Step 2: Calculate reset gate**

$$
r_t=\sigma(W_rx_t+U_rh_{t-1}+b_r)
$$

Determines how much previous information should contribute to the candidate state.

**Step 3: Calculate candidate hidden state**

$$
\tilde h_t=\tanh(W_hx_t+U_h(r_t\odot h_{t-1})+b_h)
$$

Generates new candidate information.

**Step 4: Calculate update gate**

$$
z_t=\sigma(W_zx_t+U_zh_{t-1}+b_z)
$$

Determines the balance between old information and new candidate information.

**Step 5: Calculate final hidden state**

$$
h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t
$$

Combines the old and new information.

**Step 6: Pass information forward**

The new hidden state becomes the previous hidden state for the next time step.

$$
h_t\rightarrow h_{t+1}
$$

This process continues until the entire sequence has been processed.

---

## 8. How Does GRU Learn What to Remember and Forget?

This is one of the most important concepts in understanding GRU.

A common question is\:

**How does the GRU know which information is important? How does it know when to open or close its gates?**

The answer is: it learns through backpropagation through time (BPTT) and gradient descent.

The gates are not manually programmed with rules. Their weights and biases are learned from training data.

### 8.1 Initial parameters

Each gate contains trainable parameters.

| Component | Trainable parameters |
|--------|--------|
| Reset gate | $W_r,U_r,b_r$ |
| Update gate | $W_z,U_z,b_z$ |
| Candidate state | $W_h,U_h,b_h$ |

Initially, these weights are usually randomly initialized.

Therefore, the GRU initially has no meaningful understanding of what to retain or discard.

### 8.2 Forward propagation

Suppose we train a GRU-based language model.

Input\:

*"The capital of Nepal is"*

Expected output\:

*"Kathmandu"*

The GRU processes the input sequence and generates its hidden states.

The final hidden state is passed to a Dense layer and Softmax function to predict the next word.

$$
\hat y_t=\operatorname{Softmax}(W_oh_t+b_o)
$$

The predicted probability distribution is compared with the actual target.

### 8.3 Calculate loss

For multiclass word prediction, categorical cross-entropy is commonly used.

$$
L=-\sum_{i=1}^{V}y_i\log(\hat y_i)
$$

Where\:

- $V$ \= Vocabulary size.
- $y_i$ \= Actual target probability.
- $\hat y_i$ \= Predicted probability.

If the correct word receives a low probability, the loss becomes high.

### 8.4 Backpropagation Through Time

BPTT calculates how much each parameter contributed to the prediction error.

The error is propagated backward through the sequence.

For example\:

$$
x_1\rightarrow h_1\rightarrow h_2
\rightarrow h_3\rightarrow \hat y
$$

During backpropagation\:

$$
\hat y\rightarrow h_3\rightarrow h_2
\rightarrow h_1
$$

The gradients are used to update the weights of all three components: reset gate, update gate and candidate state.

### 8.5 Weight updates

Using gradient descent\:

$$
W_{\text{new}}=W_{\text{old}}-\eta
\frac{\partial L}{\partial W}
$$

Similarly\:

$$
b_{\text{new}}=b_{\text{old}}-\eta
\frac{\partial L}{\partial b}
$$

Where $\eta$ represents the learning rate.

The same principle applies to all trainable parameters.

### 8.6 How do gates learn their behavior?

Consider two situations\:

**Situation A: Previous information is important**

Suppose a word occurring earlier in the sentence is necessary to predict the next word.

If the model loses that information, its prediction error increases.

Backpropagation adjusts the gate parameters so that useful information is retained more effectively in similar contexts.

With our update-gate convention, this can encourage a smaller $z_t$, retaining more of the previous hidden state.

**Situation B: Previous information is irrelevant**

Suppose the sequence changes topic, and old contextual information is no longer useful.

The model may learn to generate a new candidate state and use a larger update gate to replace old information.

Similarly, the reset gate learns how much previous information should contribute to constructing that candidate.

**Important understanding\:**

The gates do not independently decide what is important. Their behavior emerges from the optimization process, which minimizes the prediction error across training examples.

---

## 9. How GRU Solves the Vanishing Gradient Problem

### 9.1 Understanding the problem in traditional RNN

In a traditional RNN\:

$$
h_t=\tanh(W_xx_t+W_hh_{t-1}+b)
$$

During BPTT, gradients are repeatedly multiplied by derivatives of activation functions and recurrent weights.

A simplified expression is\:

$$
\frac{\partial L}{\partial h_k}
=
\frac{\partial L}{\partial h_t}
\prod_{i=k+1}^{t}
\frac{\partial h_i}{\partial h_{i-1}}
$$

If these derivatives have magnitudes smaller than 1, repeated multiplication can make the gradient extremely small.

As a result, earlier time steps receive very little learning signal.

### 9.2 GRU's solution

GRU introduces an additive path through its hidden-state update\:

$$
h_t=(1-z_t)h_{t-1}+z_t\tilde h_t
$$

Consider the direct contribution of the previous hidden state\:

$$
\frac{\partial h_t}{\partial h_{t-1}}
$$

Ignoring the indirect dependencies through gates and candidate state for a moment, the direct path contributes\:

$$
1-z_t
$$

Therefore, when the update gate is small\:

$$
z_t\approx0
$$

$$
\frac{\partial h_t}{\partial h_{t-1}}\approx1
$$

This allows information and gradients to travel across multiple time steps more effectively.

This is an important reason GRU handles long-term dependencies better than a traditional RNN.

**Note\:** GRU reduces the vanishing gradient problem but does not eliminate it completely. The gates and candidate-state transformations also contribute to the full gradient.

---

## 10. GRU vs Traditional RNN vs LSTM

GRU and LSTM are both advanced RNN architectures. Both use gates to control information flow.

However, their internal structures are different.
![](../images/gru/rnn_gru_lstm_comparison.jpg)

### Architectural differences

| Feature | Traditional RNN | GRU | LSTM |
|--------|--------|--------|--------|
| Gates | None | 2 | 3 |
| Reset gate | No | Yes | No |
| Update gate | No | Yes | No |
| Forget gate | No | No | Yes |
| Input gate | No | No | Yes |
| Output gate | No | No | Yes |
| Cell state | No | No | Yes |
| Hidden state | Yes | Yes | Yes |
| Architecture | Simple | Moderate | Complex |

### 10.1 GRU vs LSTM: Internal architecture

**LSTM has three gates\:**

1. Forget gate: Determines what information to remove from cell state.
2. Input gate: Determines what new information to add to cell state.
3. Output gate: Determines what information to expose as hidden state.

It maintains two separate states\:

- Cell state $C_t$\: Long-term memory.
- Hidden state $h_t$\: Current output and recurrent representation.

**GRU has two gates\:**

1. Reset gate: Controls previous information used in candidate generation.
2. Update gate: Controls the combination of old hidden state and candidate state.

It maintains only one state\:

\- Hidden state $h_t$\.

### 10.2 Why does GRU combine gates?

In LSTM, the forget gate and input gate perform separate operations.

GRU combines their roles through its update mechanism.

The update gate determines the amount of old information retained and new information incorporated.

This reduces the number of gate computations and parameters.

However, GRU does not have an independent output gate or a separate cell state like LSTM.

### 10.3 Which one is better?

There is no universally better architecture.

| Situation | Possible choice |
|--------|--------|
| Smaller model | GRU |
| Lower computational overhead | GRU |
| Complex long-term dependencies | LSTM or GRU |
| Need separate cell and hidden states | LSTM |
| Faster experimentation | GRU |
| Limited training resources | GRU |

The best architecture depends on the dataset, sequence length, model size, hardware and task.

---

## 11. Number of Parameters in GRU

Understanding parameter count is important because it explains why GRU is generally smaller than LSTM.

Let\:

- $d$ \= Input dimension.
- $h$ \= Number of hidden units.

Each GRU gate has\:

- Input weights: $d\times h$
- Recurrent weights: $h\times h$
- Bias: $h$

GRU has three transformations: reset gate, update gate and candidate state.

Therefore\:

$$
P_{\text{GRU}}=3(dh+h^2+h)
$$

$$
\boxed{P_{\text{GRU}}=3h(d+h+1)}
$$

### Example

Suppose\:

$$
d=100,\quad h=128
$$

Then\:

$$
P=3(100\times128+128\times128+128)
$$

$$
P=3(12800+16384+128)
$$

$$
\boxed{P=87,936}
$$

This assumes the common formulation with one bias vector per transformation.

For comparison, a conventional LSTM with four transformations has\:

$$
P_{\text{LSTM}}=4h(d+h+1)
$$

$$
P_{\text{LSTM}}=117,248
$$

GRU therefore has fewer parameters under these assumptions.

**Implementation note\:** Actual parameter counts can differ depending on the framework, number of bias vectors, and reset-after configuration.

---

## 12. Implementing GRU Using Python

Let's implement GRU using both TensorFlow/Keras and PyTorch.

### 12.1 GRU using TensorFlow / Keras

Keras provides a built-in `GRU` layer.

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, GRU, Dense, Dropout

model = Sequential([
    # Convert word indices into dense vectors
    Embedding(
        input_dim=10000,
        output_dim=128,
        input_length=100
    ),

    # GRU layer
    GRU(
        units=128,
        return_sequences=False
    ),

    Dropout(0.3),

    # Output layer
    Dense(64, activation="relu"),

    # Predict one of 10 classes
    Dense(10, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()
```

**Understanding the architecture\:**

| Layer | Purpose |
|--------|--------|
| Embedding | Converts word indices into dense vectors |
| GRU(128) | Extracts sequential information |
| Dropout | Reduces overfitting |
| Dense(64) | Learns additional representations |
| Dense(10) | Produces class probabilities |

### 12.2 Understanding `return_sequences`

This is an important parameter when building RNN architectures.

GRU can return either the final hidden state or the hidden states from every time step.

**Case 1: `return_sequences=False`**

```python
GRU(128, return_sequences=False)
```

Suppose the input sequence has 100 time steps.

The output shape is\:

$$
(batch\_size,128)
$$

Only the final hidden state is returned.

Useful for\:

- Sentiment classification.
- Text classification.
- Sequence-to-one prediction.

**Case 2: `return_sequences=True`**

```python
GRU(128, return_sequences=True)
```

The output shape becomes\:

$$
(batch\_size,100,128)
$$

It returns the hidden state for every time step.

Useful for\:

- Sequence labeling.
- Named Entity Recognition.
- Stacked GRU architectures.
- Sequence-to-sequence prediction.

### 12.3 Stacked GRU

We can also stack multiple GRU layers.

```python
model = Sequential([
    Embedding(10000, 128),

    GRU(128, return_sequences=True),

    GRU(64, return_sequences=False),

    Dense(64, activation="relu"),

    Dense(1, activation="sigmoid")
])
```

Here\:

1. First GRU processes the input sequence and returns all hidden states.
2. Second GRU receives those hidden states and extracts higher-level sequential representations.
3. Dense layers perform final classification.

Why must the first GRU use `return_sequences=True`?

Because the second GRU expects a sequence as input, not just a single hidden-state vector.

---

### 12.4 GRU using PyTorch

PyTorch provides `torch.nn.GRU`\.

```python
import torch
import torch.nn as nn

class GRUModel(nn.Module):

    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):

        # GRU output and final hidden state
        output, hidden = self.gru(x)

        # Take the final time-step output
        last_output = output[:, -1, :]

        # Classification
        prediction = self.fc(last_output)

        return prediction

model = GRUModel(
    input_size=100,
    hidden_size=128,
    num_classes=5
)

# Example input
x = torch.randn(32, 20, 100)

output = model(x)

print(output.shape)
```

Output\:

```text
torch.Size([32, 5])
```

Understanding the input\:

$$
(batch,sequence\_length,input\_size)
$$

Here\:

- 32 = Batch size.
- 20 = Time steps.
- 100 = Features per time step.

Understanding the GRU output\:

```python
output, hidden = self.gru(x)
```

- `output`\: Hidden states from every time step.
- `hidden`\: Final hidden state for each GRU layer and direction.

For a single-layer, unidirectional GRU\:

$$
output.shape=(32,20,128)
$$

$$
hidden.shape=(1,32,128)
$$

---

## 13. Advanced GRU Architectures

After understanding the basic GRU, let's look at some variations used in real-world applications.

### 13.1 Bidirectional GRU (BiGRU)

A normal GRU processes a sequence in one direction\:

$$
x_1\rightarrow x_2\rightarrow x_3\rightarrow x_4
$$

However, sometimes future context is also important.

A Bidirectional GRU processes the sequence in two directions.
![](../images/gru/bi_gru.jpg)

**Forward GRU\:**

$$
x_1\rightarrow x_2\rightarrow x_3\rightarrow x_4
$$

**Backward GRU\:**

$$
x_4\rightarrow x_3\rightarrow x_2\rightarrow x_1
$$

The two outputs are combined.

$$
h_t=[\overrightarrow{h_t};\overleftarrow{h_t}]
$$

Where `;` represents concatenation.

If each GRU has 128 hidden units\:

$$
Output\ dimension=128+128=256
$$

**Why is it useful?**

Consider the sentence\:

*"He went to the bank to deposit money."*

The word "bank" can have multiple meanings.

Using both previous and future context helps the model understand its meaning.

Keras implementation\:

```python
from tensorflow.keras.layers import Bidirectional, GRU

model.add(
    Bidirectional(
        GRU(128, return_sequences=True)
    )
)
```

Applications\:

- Named Entity Recognition.
- Speech recognition.
- Text classification.
- Natural Language Processing.

**Limitation\:** Bidirectional GRU generally requires access to the complete sequence, so it is not suitable for strictly real-time causal prediction where future inputs are unavailable.

### 13.2 GRU Encoder-Decoder Architecture

This architecture is commonly used for sequence-to-sequence tasks.
![](../images/gru/gru_encoder_decoder.jpg)

It contains two main components.

**Encoder\:**

- Receives the input sequence.
- Processes it using GRU.
- Produces a final hidden state representing the input.

**Decoder\:**

- Receives the encoder's final hidden state.
- Generates the output sequence step by step.

Example\:

Input\:

*"How are you?"*

Output\:

*"I am fine."*

This is useful for\:

- Machine translation.
- Text summarization.
- Conversational systems.
- Sequence generation.

Traditional encoder-decoder architectures may use a single context vector. Attention mechanisms can improve performance by allowing the decoder to access different encoder outputs rather than relying only on the final hidden state.

---

## 14. Applications of GRU

GRU is widely used in sequential data processing.

| Application | How GRU is used |
|--------|--------|
| NLP | Language modeling and text classification |
| Sentiment analysis | Understanding positive and negative opinions |
| Machine translation | Encoding and generating sequences |
| Speech recognition | Processing audio feature sequences |
| Time-series forecasting | Predicting future values |
| Stock prediction | Learning historical price patterns |
| Weather forecasting | Learning temporal weather patterns |
| Anomaly detection | Identifying unusual sequential behavior |
| Human activity recognition | Processing sensor sequences |

### Example: Time-series forecasting

Suppose we have daily temperature data\:

$$
[20,22,21,24,25,23,26]
$$

We want to predict the next day's temperature.

The GRU processes historical values and learns temporal relationships.

Input\:

$$
X=[20,22,21,24,25,23,26]
$$

Output\:

$$
\hat y=27
$$

The predicted value is based on patterns learned from historical training data.

---

## 15. Advantages of GRU

1. **Simpler architecture\:** GRU has fewer gates than LSTM.
2. **Fewer parameters\:** It generally requires less memory and computation.
3. **Faster training\:** It can train faster than LSTM in many settings.
4. **Long-term dependencies\:** It can preserve information across longer sequences than traditional RNNs.
5. **Efficient memory management\:** Its gates regulate information flow.
6. **Flexible\:** It can be used for classification, prediction and sequence generation.
7. **No separate cell state\:** Its architecture is simpler because it maintains only a hidden state.

## 16. Disadvantages of GRU

1. **Vanishing gradients are not completely eliminated\:** Very long dependencies can still be difficult to learn.
2. **Limited memory control\:** It does not have a separate cell state like LSTM.
3. **Sequential computation\:** Time steps depend on previous hidden states, limiting parallel processing across time.
4. **Performance depends on data\:** GRU is not always better or faster than LSTM.
5. **Long sequences\:** Transformers and other architectures may perform better for some long-range sequence tasks.
6. **Hyperparameter sensitivity\:** Performance depends on hidden units, learning rate, sequence length and other parameters.

---

## 17. Important Mathematical Equations — GRU Cheatsheet

These are the main equations you should remember.

**1\. Reset gate**

$$
r_t=\sigma(W_rx_t+U_rh_{t-1}+b_r)
$$

---

**2\. Update gate**

$$
z_t=\sigma(W_zx_t+U_zh_{t-1}+b_z)
$$

---

**3\. Candidate hidden state**

$$
\tilde h_t=\tanh(W_hx_t+
U_h(r_t\odot h_{t-1})+b_h)
$$

---

**4\. Final hidden state**

$$
h_t=(1-z_t)\odot h_{t-1}
+z_t\odot\tilde h_t
$$

---

**5\. Parameter count**

$$
P=3h(d+h+1)
$$

---

**6\. Weight update**

$$
W_{\text{new}}=W_{\text{old}}-
\eta\frac{\partial L}{\partial W}
$$

## 18. Common Exam and Interview Questions

**Q1. What is GRU?**

GRU is a gated recurrent neural network architecture designed to learn sequential dependencies and overcome the vanishing gradient limitations of traditional RNNs. It uses reset and update gates to control information flow.

**Q2. What are the two gates in GRU?**

- Reset gate.
- Update gate.

**Q3. What is the purpose of the reset gate?**

It controls how much previous hidden-state information is used when generating the candidate hidden state.

**Q4. What is the purpose of the update gate?**

It controls how much previous hidden-state information is retained and how much new candidate information is incorporated.

**Q5. Does GRU have a separate cell state?**

No. GRU uses a single hidden state to store and transfer sequential information.

**Q6. How does GRU solve the vanishing gradient problem?**

Its gated additive hidden-state update creates a relatively direct path for information and gradients to flow across time steps, helping preserve long-term dependencies.

**Q7. Why is GRU faster than LSTM?**

GRU generally has fewer gates, fewer parameters and less computational overhead than LSTM, although actual speed depends on implementation and hardware.

**Q8. Can GRU be used for NLP?**

Yes. It is used in language modeling, sentiment analysis, machine translation, text classification and sequence generation.

**Q9. What is Bidirectional GRU?**

It is a GRU architecture that processes sequences in both forward and backward directions, allowing it to use past and future context.

---

## 19. Final Conceptual Understanding
The easiest way to remember the GRU architecture is\:
![](../images/gru/gru_conceptual.jpg)
| Component | Think of it as |
|--------|--------|
| Reset gate | How much past information should influence new candidate information? |
| Candidate state | What new information can I generate? |
| Update gate | How much should I retain versus replace? |
| Hidden state | What information should I carry forward? |

The complete process\:

1. Receive the current input and previous hidden state.
2. Reset gate controls the historical information used for candidate generation.
3. Candidate state generates new information.
4. Update gate decides the balance between old and new information.
5. Final hidden state is passed to the next time step.
6. BPTT adjusts all trainable weights and biases based on prediction errors.

**The most important distinction to remember\:**

- Reset gate controls the use of past information when creating new candidate information.
- Update gate controls the combination of past information and new candidate information.

That is the fundamental working principle of GRU.

---

## 20. Quick Revision: GRU vs LSTM

# GRU

- 2 gates
- 1 hidden state
- No separate cell state
- Fewer parameters
- Simpler architecture

# LSTM

- 3 gates
- Hidden state + cell state
- Separate memory pathway
- More parameters
- More control over memory

**My recommendation for studying GRU\:** Focus especially on the mathematical operations of the reset gate, update gate, candidate state and final hidden state. Also understand how the gates learn through BPTT. If you understand these concepts rather than simply memorizing equations, you will be able to explain GRU architecture, its working, and its difference from LSTM in both exams and technical interviews.
