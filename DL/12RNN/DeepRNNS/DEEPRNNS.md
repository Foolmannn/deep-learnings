

# Deep RNNs, Stacked RNNs, Stacked LSTMs &amp; Stacked GRUs

## Detailed Deep Learning Study Notes

Deep RNN architectures extend traditional recurrent neural networks by stacking multiple recurrent layers on top of one another. Instead of learning only one level of temporal representation, they learn hierarchical representations of sequential data.

These architectures are particularly useful in\:

- Natural Language Processing (NLP)
- Machine translation
- Text generation
- Speech recognition
- Sentiment analysis
- Time-series forecasting
- Sequence classification
- Video understanding

We will cover the architecture, mathematical operations, forward propagation, backpropagation, implementation using TensorFlow/Keras, advantages, limitations, and comparisons.

---

# 1. Introduction to Deep RNNs

## 1.1 What is a Deep RNN?

A Deep Recurrent Neural Network (Deep RNN) is a recurrent neural network containing multiple recurrent layers arranged vertically.

A traditional RNN has a single recurrent layer that processes sequential information over time.

A Deep RNN has multiple recurrent layers, where the output sequence of one recurrent layer becomes the input sequence of the next recurrent layer.

**Traditional RNN\:**

**Deep RNN\:**

The key difference is that a Deep RNN has multiple levels of recurrent processing.

### Why do we need Deep RNNs?

Consider the sentence\:

> The movie was not particularly good, although the acting was excellent.

Understanding this sentence requires more than recognizing individual words.

A network needs to learn\:

1. Lower-level information: Word patterns and local relationships.
2. Intermediate-level information: Phrase structures and relationships between words.
3. Higher-level information: Sentence-level meaning, context, and sentiment.

A single recurrent layer may struggle to learn all these levels effectively.

Multiple recurrent layers allow the network to learn increasingly abstract representations.

## 1.2 Hierarchical representation learning

A Deep RNN learns representations at different levels.

For example\:

| Layer | What it may learn |
|--------|--------|
| Input | Word embeddings |
| RNN Layer 1 | Local word patterns and short-term dependencies |
| RNN Layer 2 | Phrase-level and contextual relationships |
| RNN Layer 3 | Higher-level sentence representations |
| Dense layer | Final prediction |

**Important\:** These are intuitive interpretations, not fixed rules. Neural networks learn representations automatically, and each layer's learned behavior depends on the training data and objective.

---

# 2. Stacked RNNs

## 2.1 What is a Stacked RNN?

A Stacked RNN is an architecture in which multiple RNN layers are placed one above another.

Each RNN layer processes the sequence and passes its output sequence to the next recurrent layer.

Suppose we have three recurrent layers\:

- RNN Layer 1
- RNN Layer 2
- RNN Layer 3

The output of Layer 1 becomes the input of Layer 2, and the output of Layer 2 becomes the input of Layer 3.

## 2.2 Mathematical representation

Let's understand the mathematical operations.

Let\:

- $x_t$ \= Input at time step $t$
- $h_t^{(1)}$ \= Hidden state of first RNN layer
- $h_t^{(2)}$ \= Hidden state of second RNN layer
- $h_t^{(3)}$ \= Hidden state of third RNN layer

For the first layer\:

$$
h_t^{(1)} =
\tanh(W_{xh}^{(1)}x_t+
W_{hh}^{(1)}h_{t-1}^{(1)}+b^{(1)})
$$

For the second layer\:

$$
h_t^{(2)} =
\tanh(W_{xh}^{(2)}h_t^{(1)}+
W_{hh}^{(2)}h_{t-1}^{(2)}+b^{(2)})
$$

For the third layer\:

$$
h_t^{(3)} =
\tanh(W_{xh}^{(3)}h_t^{(2)}+
W_{hh}^{(3)}h_{t-1}^{(3)}+b^{(3)})
$$

Finally, the output may be calculated as\:

$$
y_t = W_{hy}h_t^{(3)}+b_y
$$

Notice something important\:

- The first layer receives the original input $x_t$\.
- The second layer receives the hidden representation of the first layer.
- The third layer receives the hidden representation of the second layer.

Each layer also maintains its own recurrent hidden state across time.

## 2.3 Understanding two dimensions of recurrence

Stacked RNNs operate across two dimensions\:

**1\. Temporal dimension**

Each recurrent layer maintains information from previous time steps.

$$
h_t^{(l)} \leftarrow h_{t-1}^{(l)}
$$

**2\. Depth dimension**

Each layer receives representations from the previous layer at the same time step.

$$
h_t^{(l)} \leftarrow h_t^{(l-1)}
$$

This means information flows\:

- Horizontally across time.
- Vertically across layers.

This is the fundamental structure of a Deep RNN.

## 2.4 Forward propagation in a Stacked RNN

Consider a sequence containing four inputs\:

$$
X=[x_1,x_2,x_3,x_4]
$$

Suppose we have two RNN layers.

**Step 1: First time step**

The first layer processes $x_1$\:

$$
h_1^{(1)}=RNN_1(x_1,h_0^{(1)})
$$

The second layer receives the first layer's output\:

$$
h_1^{(2)}=RNN_2(h_1^{(1)},h_0^{(2)})
$$

**Step 2: Second time step**

$$
h_2^{(1)}=RNN_1(x_2,h_1^{(1)})
$$

$$
h_2^{(2)}=RNN_2(h_2^{(1)},h_1^{(2)})
$$

**Step 3: Third time step**

$$
h_3^{(1)}=RNN_1(x_3,h_2^{(1)})
$$

$$
h_3^{(2)}=RNN_2(h_3^{(1)},h_2^{(2)})
$$

**Step 4: Fourth time step**

$$
h_4^{(1)}=RNN_1(x_4,h_3^{(1)})
$$

$$
h_4^{(2)}=RNN_2(h_4^{(1)},h_3^{(2)})
$$

The final output can be obtained from the second layer's output.

## 2.5 Backpropagation in Stacked RNNs

Training a Stacked RNN involves Backpropagation Through Time (BPTT).

However, gradients now propagate through two dimensions\:

1. Across time steps.
2. Across recurrent layers.

Suppose the final loss is\:

$$
L = Loss(y,\hat y)
$$

The loss gradient propagates backward\:

- From the output layer to the top recurrent layer.
- From the top recurrent layer to lower recurrent layers.
- Through previous time steps within each recurrent layer.

The network updates all trainable parameters\:

- Input-to-hidden weights.
- Hidden-to-hidden recurrent weights.
- Biases.
- Output weights.

### Problems

Stacked vanilla RNNs still suffer from\:

**Vanishing gradients\:** Gradients become extremely small during backpropagation, making it difficult to learn long-term dependencies.

**Exploding gradients\:** Gradients become excessively large, causing unstable training.

**Increased computational cost\:** More layers require more operations and memory.

**Training difficulty\:** Deeper recurrent networks can be harder to optimize.

These limitations motivate using LSTM and GRU cells in deeper recurrent architectures.

---

# 3. Stacked LSTMs

## 3.1 What is a Stacked LSTM?

A Stacked LSTM is a deep recurrent architecture formed by stacking multiple LSTM layers.

Each LSTM layer contains its own\:

- Forget gate
- Input gate
- Candidate cell state
- Output gate
- Cell state
- Hidden state

Unlike a vanilla RNN, an LSTM maintains both a hidden state and a cell state.

The main purpose is to combine\:

- The long-term memory capabilities of LSTMs.
- The hierarchical representation learning capabilities of deep networks.

## 3.2 Internal structure of each LSTM layer

Recall the LSTM equations.

An LSTM receives\:

$$
x_t,\ h_{t-1},\ C_{t-1}
$$

Where\:

- $x_t$ \= Current input.
- $h_{t-1}$ \= Previous hidden state.
- $C_{t-1}$ \= Previous cell state.

**Forget gate\:**

$$
f_t=\sigma(W_f[x_t,h_{t-1}]+b_f)
$$

**Input gate\:**

$$
i_t=\sigma(W_i[x_t,h_{t-1}]+b_i)
$$

**Candidate cell state\:**

$$
\tilde C_t=\tanh(W_C[x_t,h_{t-1}]+b_C)
$$

**Cell state update\:**

$$
C_t=f_t\odot C_{t-1}
+i_t\odot\tilde C_t
$$

**Output gate\:**

$$
o_t=\sigma(W_o[x_t,h_{t-1}]+b_o)
$$

**Hidden state update\:**

$$
h_t=o_t\odot\tanh(C_t)
$$

These operations happen independently inside every LSTM layer.

## 3.3 How do multiple LSTM layers communicate?

Consider a two-layer LSTM.

At time step $t$\:

**First LSTM layer\:**

$$
(h_t^{(1)},C_t^{(1)}) =
LSTM_1(x_t,h_{t-1}^{(1)},C_{t-1}^{(1)})
$$

**Second LSTM layer\:**

$$
(h_t^{(2)},C_t^{(2)}) =
LSTM_2(h_t^{(1)},h_{t-1}^{(2)},C_{t-1}^{(2)})
$$

Notice\:

- The first layer receives the original input.
- The second layer receives the first layer's hidden state.
- Each layer maintains a separate cell state.
- Each layer maintains a separate hidden state.

**Important concept\:**

The cell state of the first LSTM layer is not directly passed to the second LSTM layer.

The second layer receives the first layer's output (hidden representation). It maintains its own cell state and hidden state.

This distinction is extremely important.

## 3.4 Example: Understanding stacked LSTM representations

Consider the sentence\:

> I watched the movie yesterday, and it was surprisingly amazing.

Imagine a three-layer LSTM.

| Layer | Possible learned representation |
|--------|--------|
| Layer 1 | Word-level information and local dependencies |
| Layer 2 | Phrase relationships and contextual information |
| Layer 3 | Higher-level sentence meaning and sentiment |

At every time step, the first layer processes a word embedding and produces a representation.

The second layer processes that representation and produces a more abstract representation.

The third layer processes the second layer's representation.

Finally, a Dense layer can classify the sentence as positive or negative.

This is a conceptual illustration of hierarchical learning, not a manually assigned task for each layer.

## 3.5 Stacked LSTM architecture for sequence classification
Typical flow\:

$$
Input \rightarrow Embedding
\rightarrow LSTM_1
\rightarrow LSTM_2
\rightarrow Dense
\rightarrow Output
$$

For sentiment analysis\:

- Input: Movie review.
- Embedding: Converts words into vectors.
- LSTM 1: Processes sequential word representations.
- LSTM 2: Learns deeper sequence representations.
- Dense: Produces classification.
- Sigmoid: Predicts positive or negative probability.

## 3.6 Keras implementation: Stacked LSTM

Let's implement a two-layer LSTM for sentiment classification.

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense,
    Dropout
)

vocab_size = 10000
embedding_dim = 128
max_length = 200

model = Sequential([
    Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        input_length=max_length
    ),

    # First LSTM layer
    LSTM(
        128,
        return_sequences=True
    ),

    Dropout(0.3),

    # Second LSTM layer
    LSTM(
        64,
        return_sequences=False
    ),

    Dropout(0.3),

    Dense(32, activation="relu"),

    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()
```

### Understanding `return_sequences`

This is one of the most important concepts when building stacked recurrent networks.

In Keras\:

```python
LSTM(128, return_sequences=True)
```

Returns the output at every time step.

For an input sequence\:

$$
(batch,\ timesteps,\ features)
$$

The output shape is\:

$$
(batch,\ timesteps,\ units)
$$

For example\:

```text
Input:  (32, 100, 128)

LSTM(64, return_sequences=True)

Output: (32, 100, 64)
```

The next LSTM layer receives the complete sequence of 100 outputs.

If we use\:

```python
LSTM(64, return_sequences=False)
```

Only the final output is returned.

```text
Input:  (32, 100, 128)

LSTM(64, return_sequences=False)

Output: (32, 64)
```

The second LSTM layer cannot receive the full temporal sequence from the first layer in this configuration.

**Rule for stacking LSTMs\:**

- Intermediate LSTM layers generally require `return_sequences=True`\.
- The final LSTM layer can use `return_sequences=False` when only a sequence-level representation is needed.

---

# 4. Stacked GRUs

## 4.1 What is a Stacked GRU?

A Stacked GRU is a deep recurrent architecture consisting of multiple GRU layers.

GRU (Gated Recurrent Unit) is a recurrent architecture designed to address the vanishing gradient problem of traditional RNNs.

It uses two main gates\:

1. Update gate.
2. Reset gate.

Unlike LSTM, GRU does not maintain a separate cell state.

It maintains only a hidden state.

The primary goal of stacking GRU layers is to learn deeper sequential representations while benefiting from GRU's relatively simple internal structure.

## 4.2 Internal structure of GRU

A GRU receives\:

$$
x_t,\ h_{t-1}
$$

**Update gate\:**

$$
z_t=\sigma(W_z[x_t,h_{t-1}]+b_z)
$$

Controls how much new information should replace the previous hidden state.

**Reset gate\:**

$$
r_t=\sigma(W_r[x_t,h_{t-1}]+b_r)
$$

Controls how much previous information should be considered when computing candidate information.

**Candidate hidden state\:**

Using one common convention\:

$$
\tilde h_t=
\tanh(W_h[x_t,r_t\odot h_{t-1}]+b_h)
$$

**Final hidden state\:**

$$
h_t=(1-z_t)\odot h_{t-1}
+z_t\odot\tilde h_t
$$

Note: Some textbooks and implementations define the update gate in the opposite direction. The interpretation of the gate must always be matched with the equation being used.

## 4.3 How stacked GRU layers work

Consider a two-layer GRU.

First layer\:

$$
h_t^{(1)}=GRU_1(x_t,h_{t-1}^{(1)})
$$

Second layer\:

$$
h_t^{(2)}=GRU_2(h_t^{(1)},h_{t-1}^{(2)})
$$

The first layer processes the original input sequence.

The second layer processes the first layer's hidden representations.

Each GRU layer maintains its own hidden state.

Unlike LSTM, there is no separate cell state.

## 4.4 Keras implementation: Stacked GRU

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    GRU,
    Dense,
    Dropout
)

model = Sequential([
    Embedding(
        input_dim=10000,
        output_dim=128,
        input_length=200
    ),

    # First GRU layer
    GRU(
        128,
        return_sequences=True
    ),

    Dropout(0.3),

    # Second GRU layer
    GRU(
        64,
        return_sequences=False
    ),

    Dropout(0.3),

    Dense(32, activation="relu"),

    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()
```

The architecture is similar to Stacked LSTM, but the recurrent units are GRUs.

---

---

# 5. Comparison: Stacked RNN vs Stacked LSTM vs Stacked GRU

All three architectures use multiple recurrent layers, but their internal mechanisms are different.

## 5.1 Architectural comparison

**Vanilla RNN**

One hidden state; simple recurrence.

**LSTM**

Three gates and separate cell state.

**GRU**

Two gates and one hidden state.

## 5.2 Detailed comparison table

| Feature | Stacked RNN | Stacked LSTM | Stacked GRU |
|--------|--------|--------|--------|
| Recurrent unit | Vanilla RNN | LSTM | GRU |
| Gates | None | 3 | 2 |
| Hidden state | Yes | Yes | Yes |
| Separate cell state | No | Yes | No |
| Long-term dependencies | Difficult | Good | Good |
| Vanishing gradient | More severe | Reduced | Reduced |
| Parameters | Fewer | More | Usually fewer than LSTM |
| Training speed | Fast per unit | Usually slower | Often faster than LSTM |
| Memory usage | Lower | Higher | Usually lower than LSTM |

## 5.3 Why is GRU generally faster than LSTM?

An LSTM has four major transformations\:

- Forget gate.
- Input gate.
- Candidate cell state.
- Output gate.

A GRU has three major transformations\:

- Update gate.
- Reset gate.
- Candidate hidden state.

For an input dimension $d$ and hidden dimension $h$, approximate parameter counts for one recurrent layer are\:

**LSTM\:**

$$
P_{LSTM}=4h(d+h+1)
$$

**GRU (standard reset-after implementation)\:**

$$
P_{GRU}=3h(d+h+2)
$$

The exact GRU count depends on implementation details, including bias configuration.

For the same input and hidden dimensions, GRUs generally have fewer parameters.

Consequently, GRUs can be\:

- Faster to train.
- Less memory-intensive.
- More computationally efficient.

However, faster does not automatically mean better performance. The best architecture depends on the dataset and task.

## 5.4 When should we use each architecture?

| Situation | Suitable architecture |
|--------|--------|
| Simple sequential patterns | Stacked RNN |
| Long-term dependencies | Stacked LSTM |
| Limited computational resources | Stacked GRU |
| Complex language sequences | Stacked LSTM or GRU |
| Fast experimentation | Stacked GRU |
| Simple time-series prediction | Stacked GRU or LSTM |
| Small sequential dataset | A simpler model may be sufficient |

---

# 6. Deep RNN Backpropagation: How Training Works

One of the most important concepts in deep recurrent networks is understanding how gradients flow through multiple recurrent layers.

In a normal feedforward neural network, backpropagation happens through layers.

In a recurrent neural network, backpropagation also happens through time.

In a Deep RNN, both happen simultaneously.

## 6.1 Two-dimensional gradient propagation

Consider a two-layer RNN processing a sequence of three time steps.

During training\:

1. The input sequence passes through the first recurrent layer.
2. Its output sequence passes through the second recurrent layer.
3. The final prediction is generated.
4. The loss is calculated.
5. Gradients propagate backward through the output layer.
6. Gradients propagate through the second recurrent layer.
7. Gradients propagate into the first recurrent layer.
8. Gradients propagate across previous time steps.

The same recurrent layer shares its weights across time steps.

For example, the first layer uses the same $W_{hh}^{(1)}$ at every time step.

It does not have separate recurrent weights for $t=1,t=2,t=3$\.

## 6.2 Chain rule in a Deep RNN

Suppose\:

$$
h_t^{(1)}=f_1(x_t,h_{t-1}^{(1)})
$$

$$
h_t^{(2)}=f_2(h_t^{(1)},h_{t-1}^{(2)})
$$

The loss depends on the second layer's output.

The gradient with respect to the first layer's representation involves\:

$$
\frac{\partial L}{\partial h_t^{(1)}}=
\frac{\partial L}{\partial h_t^{(2)}}
\frac{\partial h_t^{(2)}}{\partial h_t^{(1)}}
$$

But the first layer also affects future time steps through its recurrent connections.

Therefore, the total gradient must account for all future dependencies.

This is why BPTT becomes more computationally demanding as both sequence length and network depth increase.

## 6.3 Why can deeper RNNs still suffer from vanishing gradients?

LSTM and GRU reduce the vanishing gradient problem through gating mechanisms, but they do not completely eliminate it.

In a deep architecture, gradients must travel through\:

- Multiple recurrent time steps.
- Multiple vertical recurrent layers.

Repeated multiplication of derivatives can still make gradients very small or excessively large.

Possible solutions include\:

1. Using LSTM or GRU instead of vanilla RNN.
2. Gradient clipping.
3. Proper weight initialization.
4. Normalization techniques where appropriate.
5. Residual or skip connections in deeper architectures.
6. Using an appropriate sequence length.
7. Regularization to control overfitting.

### Gradient clipping

Gradient clipping limits the magnitude of gradients.

```python
optimizer = tf.keras.optimizers.Adam(
    learning_rate=0.001,
    clipnorm=1.0
)

model.compile(
    optimizer=optimizer,
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
```

If the gradient norm exceeds the specified limit, it is rescaled.

This helps prevent exploding gradients.

---

# 7. Stacked RNNs: Sequence-to-Sequence vs Sequence-to-One

Stacked recurrent networks can be used for different types of sequence problems.

## 7.1 Sequence-to-One

A complete sequence produces one prediction.

Example: Sentiment analysis.

$$
[x_1,x_2,\ldots,x_T]\rightarrow y
$$

Examples\:

- Movie review sentiment classification.
- Spam detection.
- Stock movement classification.
- Human activity classification.

For sequence-to-one tasks, the final recurrent layer usually returns only its final output.

```python
LSTM(64, return_sequences=False)
Dense(1, activation="sigmoid")
```

## 7.2 Sequence-to-Sequence

A sequence produces an output at every time step.

$$
[x_1,x_2,\ldots,x_T]
\rightarrow
[y_1,y_2,\ldots,y_T]
$$

Examples\:

- Part-of-speech tagging.
- Named entity recognition.
- Time-series forecasting at every step.
- Token-level classification.

For sequence-to-sequence tasks, the final recurrent layer must return its entire output sequence.

```python
LSTM(64, return_sequences=True)
TimeDistributed(Dense(num_classes, activation="softmax"))
```

## 7.3 What is TimeDistributed?

`TimeDistributed` applies the same layer independently to each time step.

For example\:

```python
from tensorflow.keras.layers import TimeDistributed, Dense

TimeDistributed(
    Dense(5, activation="softmax")
)
```

Suppose the recurrent layer returns\:

$$
(batch,100,64)
$$

The Dense layer has five output units.

The final output becomes\:

$$
(batch,100,5)
$$

Each of the 100 time steps receives a five-dimensional prediction.

The same Dense layer weights are shared across all time steps.

---

# 8. Bidirectional Stacked RNNs

Another extension of deep recurrent networks is the Bidirectional RNN.

A normal RNN processes sequences in one direction\:

$$
x_1\rightarrow x_2\rightarrow x_3\rightarrow x_4
$$

A Bidirectional RNN processes the sequence in both directions\:

- Forward direction: $x_1\rightarrow x_4$
- Backward direction: $x_4\rightarrow x_1$

The outputs from both directions are combined, usually through concatenation.

$$
h_t=[\overrightarrow{h_t};\overleftarrow{h_t}]
$$

A bidirectional layer can also be stacked.

For example\:

$$
Input\rightarrow BiLSTM_1
\rightarrow BiLSTM_2
\rightarrow Dense
$$

## Keras implementation

```python
from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Bidirectional,
    Dense
)
from tensorflow.keras.models import Sequential

model = Sequential([
    Embedding(10000, 128),

    Bidirectional(
        LSTM(64, return_sequences=True)
    ),

    Bidirectional(
        LSTM(32)
    ),

    Dense(1, activation="sigmoid")
])
```

### Why use Bidirectional LSTM?

Consider the sentence\:

> The bank was beside the river.

Understanding the word "bank" benefits from knowing the surrounding context.

A forward recurrent layer reads information from the past.

A backward recurrent layer reads information from the future.

Combining both can provide richer contextual representations.

**Important limitation\:** Bidirectional networks require access to the complete input sequence. They are generally unsuitable for strictly real-time causal prediction when future inputs are unavailable.

---

# 9. Residual Connections in Deep RNNs

When we increase the number of recurrent layers, training can become difficult.

One solution is a residual connection.

A residual connection provides a shortcut that allows information to bypass one or more layers.

Instead of\:

$$
h^{(2)}=F(h^{(1)})
$$

We can use\:

$$
h^{(2)}=F(h^{(1)})+h^{(1)}
$$

### Why use residual connections?

- Improve gradient flow.
- Help train deeper architectures.
- Reduce optimization difficulties.
- Allow layers to learn modifications to existing representations.

For the addition to work, both tensors must have compatible dimensions. A projection layer can be used when their dimensions differ.

Residual connections are common in deep learning architectures and can also be incorporated into deeper recurrent models.

---

# 10. Practical Keras Implementation: Comparing Stacked LSTM and GRU

Let's build three models using the same input and output structure.

We will use an example text classification task.

## 10.1 Prepare the data

```python
import tensorflow as tf

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import TextVectorization

texts = [
    "This movie was excellent",
    "The acting was amazing",
    "This film was terrible",
    "I did not like this movie"
]

labels = [1, 1, 0, 0]

vectorizer = TextVectorization(
    max_tokens=10000,
    output_sequence_length=100
)

vectorizer.adapt(texts)

X = vectorizer(tf.constant(texts))
y = tf.constant(labels)
```

This creates integer sequences representing the input text.

For a real-world project, use separate training, validation, and test datasets rather than evaluating on the training examples.

## 10.2 Build a Stacked LSTM

```python
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense,
    Dropout
)

lstm_model = Sequential([
    Embedding(10000, 128),

    LSTM(128, return_sequences=True),

    Dropout(0.3),

    LSTM(64),

    Dense(32, activation="relu"),

    Dense(1, activation="sigmoid")
])

lstm_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
```

## 10.3 Build a Stacked GRU

```python
gru_model = Sequential([
    Embedding(10000, 128),

    GRU(128, return_sequences=True),

    Dropout(0.3),

    GRU(64),

    Dense(32, activation="relu"),

    Dense(1, activation="sigmoid")
])

gru_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
```

## 10.4 Build a Stacked Vanilla RNN

```python
from tensorflow.keras.layers import SimpleRNN

rnn_model = Sequential([
    Embedding(10000, 128),

    SimpleRNN(128, return_sequences=True),

    Dropout(0.3),

    SimpleRNN(64),

    Dense(32, activation="relu"),

    Dense(1, activation="sigmoid")
])

rnn_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
```

## 10.5 Train the models

```python
history = lstm_model.fit(
    X,
    y,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)
```

You can train the GRU and vanilla RNN models using the same procedure.

For a meaningful comparison, use\:

- The same dataset splits.
- Comparable parameter budgets.
- The same evaluation metrics.
- Multiple training runs if results are variable.

Do not conclude that one architecture is better from a single small training run.

---

# 11. Important Concepts and Common Mistakes

These are particularly important when implementing deep recurrent architectures.

## 11.1 Common mistakes

| Mistake | Why it is incorrect |
|--------|--------|
| Setting `return_sequences=False` in an intermediate LSTM | The next recurrent layer receives only one vector instead of the full sequence. |
| Assuming stacked LSTMs share cell states | Each LSTM layer maintains its own cell state. |
| Assuming GRU has a separate cell state | GRU maintains only a hidden state. |
| Assuming more layers always improve accuracy | Additional depth can cause overfitting and optimization difficulties. |
| Using Bidirectional RNN for future-dependent real-time predictions | Future information is unavailable in causal prediction. |
| Ignoring gradient clipping | Exploding gradients can destabilize training. |
| Using too many recurrent units | Increases computational cost and overfitting risk. |

## 11.2 Understanding output shapes

Suppose the input is\:

$$
(batch,timesteps,features)=(32,100,128)
$$

Consider the following architecture\:

```python
model = Sequential([
    LSTM(128, return_sequences=True),
    LSTM(64, return_sequences=True),
    GRU(32, return_sequences=False),
    Dense(10, activation="softmax")
])
```

The shape transformations are\:

| Layer | Output shape |
|--------|--------|
| Input | `(32, 100, 128)` |
| LSTM(128) | `(32, 100, 128)` |
| LSTM(64) | `(32, 100, 64)` |
| GRU(32) | `(32, 32)` |
| Dense(10) | `(32, 10)` |

Notice that\:

- The first two layers return the complete sequences.
- The third layer returns only the final representation.
- The Dense layer generates ten class probabilities.

This is a common architecture for sequence classification.

## 11.3 How many recurrent layers should we use?

There is no fixed rule.

| Number of layers | Typical application |
|--------|--------|
| 1 | Simple sequential learning |
| 2 | More complex temporal patterns |
| 3 | Deeper hierarchical representations |
| 4+ | Specialized applications with sufficient data and careful optimization |

Start with one or two recurrent layers and increase depth only when experiments indicate that additional capacity is beneficial.

---

# 12. Applications of Deep and Stacked RNNs

| Application | Architecture | Explanation |
|--------|--------|--------|
| Sentiment analysis | Stacked LSTM/GRU | Understands contextual relationships in text |
| Machine translation | Encoder-decoder LSTM/GRU | Encodes and generates sequences |
| Speech recognition | Deep BiLSTM | Uses temporal and contextual information |
| Text generation | Stacked LSTM/GRU | Predicts subsequent tokens |
| Weather forecasting | Stacked LSTM/GRU | Learns temporal patterns |
| Named entity recognition | BiLSTM | Uses surrounding context for token classification |
| Human activity recognition | Stacked LSTM | Learns movement patterns from sensor sequences |

---

# 13. Important Mathematical Summary

Keep these equations together for revision.

**Vanilla RNN\:**

$$
h_t=\tanh(W_{xh}x_t+W_{hh}h_{t-1}+b)
$$

**LSTM\:**

$$
f_t=\sigma(W_f[x_t,h_{t-1}]+b_f)
$$

$$
i_t=\sigma(W_i[x_t,h_{t-1}]+b_i)
$$

$$
\tilde C_t=\tanh(W_C[x_t,h_{t-1}]+b_C)
$$

$$
C_t=f_t\odot C_{t-1}+i_t\odot\tilde C_t
$$

$$
o_t=\sigma(W_o[x_t,h_{t-1}]+b_o)
$$

$$
h_t=o_t\odot\tanh(C_t)
$$

**GRU\:**

$$
z_t=\sigma(W_z[x_t,h_{t-1}]+b_z)
$$

$$
r_t=\sigma(W_r[x_t,h_{t-1}]+b_r)
$$

$$
\tilde h_t=\tanh(W_h[x_t,r_t\odot h_{t-1}]+b_h)
$$

$$
h_t=(1-z_t)\odot h_{t-1}+z_t\odot\tilde h_t
$$

**Stacked recurrent layer\:**

$$
h_t^{(l)}=RNN_l(h_t^{(l-1)},h_{t-1}^{(l)})
$$

Where $l$ represents the layer number.

---

# 14. Final Cheatsheet

## Deep RNN Architecture Revision

**Deep RNN**

Multiple recurrent layers stacked vertically to learn hierarchical sequential representations.

---

**Stacked RNN**

- Multiple vanilla RNN layers.
- Each layer receives the previous layer's output sequence.
- Simple but vulnerable to vanishing gradients.

---

**Stacked LSTM**

- Multiple LSTM layers.
- Each layer maintains separate hidden and cell states.
- Better suited to learning long-term dependencies.
- Intermediate layers generally use `return_sequences=True`\.

---

**Stacked GRU**

- Multiple GRU layers.
- Each layer maintains its own hidden state.
- Uses update and reset gates.
- Generally has fewer parameters than LSTM.

---

**Bidirectional RNN**

- Processes information in forward and backward directions.
- Combines past and future context.
- Useful for NLP and sequence labeling.

---

**Residual RNN**

- Uses shortcut connections between layers.
- Helps gradient propagation.
- Useful for deeper architectures.

---

**Most important Keras parameter**

`return_sequences=True`

Returns outputs at every time step and is generally required for intermediate recurrent layers in a stack.
