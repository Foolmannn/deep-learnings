
# Recurrent Neural Networks (RNNs) in Deep Learning — Detailed Notes

## 1. Introduction to RNN

A **Recurrent Neural Network (RNN)** is a type of artificial neural network designed to process sequential data. Unlike traditional neural networks, RNNs have connections that allow information to flow from one time step to the next.

RNNs are particularly useful when the order of data matters.

For example\:

- **Text processing\:** Understanding sentences and predicting the next word.
- **Speech recognition\:** Converting spoken words into text.
- **Time-series forecasting\:** Predicting temperature, stock prices, or weather.
- **Language translation\:** Translating sentences from one language to another.
- **Video analysis\:** Understanding sequences of video frames.
- **Sentiment analysis\:** Determining whether a sentence expresses positive or negative sentiment.

### Why do we need RNNs?

Consider the following sentence\:

> "I am studying deep learning because I want to become an excellent machine learning engineer."

To understand the meaning of this sentence, a neural network needs to process words in their proper order.

A traditional feedforward neural network treats each input independently and does not naturally maintain information about previous inputs.

An RNN addresses this limitation by maintaining a **hidden state**, which stores information from previous time steps.

For example\:

**How an RNN processes a sentence**

**Recurrent Neural Network**

Processes each word sequentially and updates its hidden state.

**Final representation**

Contains information learned from the sequence.

The main idea is that the RNN processes the current input using both the current input and information retained from previous time steps.

---

## 2. Basic Architecture of RNN

An RNN consists of three major components\:

1. **Input layer\:** Receives the input data at each time step.
2. **Hidden layer\:** Processes the current input and previous hidden state.
3. **Output layer\:** Generates predictions based on the hidden state.

The most important component is the hidden layer because it maintains information from previous time steps.

### Basic RNN architecture
![](../images/rnn/basic_RNN_art.jpg)

An RNN can be represented in two different ways\:

**A. Folded representation**

The recurrent connection is represented as a loop.

```text
        ┌───────────────┐
        │               │
        ▼               │
Input ──► Hidden Layer ──► Output
             │
             └── Recurrent connection
```

**B. Unfolded representation**

The recurrent network is expanded across multiple time steps.
![](../images/rnn/rnn0.jpg)


In the unfolded representation\:

- $x_1, x_2, x_3$ are inputs at different time steps.
- $h_1, h_2, h_3$ are hidden states.
- $y_1, y_2, y_3$ are outputs.
- Information flows from one hidden state to the next.

The same RNN cell and weights are reused at every time step.

This is called **parameter sharing**\.

---

## 3. Working Principle of RNN

The RNN processes sequential data one element at a time.

At each time step, it performs the following operations\:

1. Receives the current input.
2. Takes the previous hidden state.
3. Combines the current input and previous hidden state.
4. Applies an activation function.
5. Generates a new hidden state.
6. Produces an output, when required.

### Mathematical representation

The basic RNN uses two main equations.

**Equation 1: Hidden state calculation**

$$
h_t = \tanh(W_{xh}x_t+W_{hh}h_{t-1}+b_h)
$$

Where\:

- $h_t$ \= Current hidden state.
- $x_t$ \= Current input.
- $h_{t-1}$ \= Previous hidden state.
- $W_{xh}$ \= Input-to-hidden weight matrix.
- $W_{hh}$ \= Hidden-to-hidden recurrent weight matrix.
- $b_h$ \= Hidden layer bias.
- $\tanh$ \= Activation function.

**Equation 2: Output calculation**

$$
y_t = g(W_{hy}h_t+b_y)
$$

Where\:

- $y_t$ \= Output at time step $t$\.
- $W_{hy}$ \= Hidden-to-output weight matrix.
- $b_y$ \= Output bias.
- $g$ \= Output activation function, such as Softmax or Sigmoid.

### Step-by-step example

Suppose an RNN receives three words\:

```text
Input sequence:

I → Love → AI
```

It processes the sequence as follows\:

**Step 1: First input**

$$
x_1 = \text{"I"}
$$

The first hidden state is calculated using the input and an initial hidden state, usually initialized to zero\:

$$
h_1=\tanh(W_{xh}x_1+W_{hh}h_0+b_h)
$$

**Step 2: Second input**

$$
x_2 = \text{"Love"}
$$

The network uses both the current input and information stored in the previous hidden state\:

$$
h_2=\tanh(W_{xh}x_2+W_{hh}h_1+b_h)
$$

**Step 3: Third input**

$$
x_3 = \text{"AI"}
$$

$$
h_3=\tanh(W_{xh}x_3+W_{hh}h_2+b_h)
$$

The final hidden state $h_3$ contains a representation influenced by all three inputs.

**Information flow through an RNN**

**Input 1: I**

**Hidden state $h_1$**

**Input 2: Love**

**Hidden state $h_2$**

**Input 3: AI**

**Hidden state $h_3$**

**Final output / prediction**

Each hidden state is influenced by the current input and the previous hidden state.

---

## 4. Hidden State in RNN

The hidden state is one of the most important concepts in RNN.

A hidden state acts as the network's internal memory. It stores a learned representation of information from previous inputs.

For example, consider\:

> "The weather in Kathmandu is cold, so I need a..."

To predict the next word, the network needs information about the earlier words.

The hidden state carries information from previous time steps to help make this prediction.

### Characteristics of hidden state

1. It stores information from previous inputs.
2. It is updated at every time step.
3. It helps the network understand sequential relationships.
4. It is passed from one RNN cell to the next.
5. It is learned during model training.

**Important\:** A hidden state is not a perfect storage system. A basic RNN can struggle to preserve useful information over long sequences.

This limitation leads to the development of LSTM and GRU networks.

---

## 5. Types of RNN Architectures

RNN architectures can be classified according to the relationship between input and output sequences.

There are four common architectures.

### A. One-to-One RNN

One input produces one output.

It is similar to a traditional neural network.

Example: Image classification.

```text
Input ───► Neural Network ───► Output
```

This architecture is not generally considered a sequential RNN application, but it is useful as a comparison.

### B. One-to-Many RNN

One input produces a sequence of outputs.

Example: Image caption generation.

An image is provided as input, and the model generates a sequence of words describing that image.

```text
           ┌──► Output 1
           │
Input ───► RNN ───► Output 2
           │
           └──► Output 3
```

Other example: Generating music sequences from an initial condition.

### C. Many-to-One RNN

A sequence of inputs produces one final output.

Example: Sentiment analysis.

Consider\:

> "This movie is amazing."

The RNN receives each word sequentially and predicts one final sentiment.

```text
Input 1 ──┐
Input 2 ──┤
Input 3 ──┼──► RNN ───► One Output
Input 4 ──┘
```

Applications\:

- Sentiment classification.
- Spam detection.
- Sequence classification.
- Activity recognition.

### D. Many-to-Many RNN

A sequence of inputs produces a sequence of outputs.

Example: Machine translation.

The input sentence is processed as a sequence, and the output is another sequence of translated words.

```text
Input 1 ──► RNN ──► Output 1
Input 2 ──► RNN ──► Output 2
Input 3 ──► RNN ──► Output 3
```

A many-to-many architecture can also have different input and output sequence lengths, as in encoder-decoder models.

### Comparison of RNN architectures

| Architecture | Input | Output | Example |
|--------|--------|--------|--------|
| One-to-One | Single | Single | Image classification |
| One-to-Many | Single | Sequence | Image captioning |
| Many-to-One | Sequence | Single | Sentiment analysis |
| Many-to-Many | Sequence | Sequence | Translation |

---

## 6. Activation Functions Used in RNN

Activation functions introduce non-linearity into the network.

Common activation functions used in RNNs include\:

### A. Tanh

The hyperbolic tangent function is commonly used in a basic RNN hidden layer.

$$
\tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}}
$$

Output range\:

$$
-1 \leq \tanh(x) \leq 1
$$

Advantages\:

- Produces both positive and negative values.
- Its output is zero-centered.
- Helps represent different input patterns.

### B. Sigmoid

The sigmoid function maps values into the range 0 to 1.

$$
\sigma(x)=\frac{1}{1+e^{-x}}
$$

It is commonly used for binary classification outputs and as a gating function in LSTM and GRU.

### C. ReLU

$$
ReLU(x)=\max(0,x)
$$

ReLU is widely used in deep learning, although Tanh is more common in the traditional vanilla RNN formulation.

---

## 7. Training of RNN

RNNs are trained using a process similar to other neural networks.

The model learns by minimizing the difference between predicted outputs and actual target outputs.

The major steps are\:

1. Forward propagation.
2. Loss calculation.
3. Backpropagation through time.
4. Weight updates using an optimizer.

### A. Forward propagation

During forward propagation, inputs are passed sequentially through the RNN.

At every time step, the hidden state is updated.

$$
h_t=\tanh(W_{xh}x_t+W_{hh}h_{t-1}+b_h)
$$

The predicted outputs are generated from the hidden states.

### B. Loss calculation

The loss function measures the difference between the predicted output and the actual output.

For classification, categorical cross-entropy is commonly used.

$$
L=-\sum_{i=1}^{C}y_i\log(\hat y_i)
$$

Where\:

- $y_i$ \= Actual target probability.
- $\hat y_i$ \= Predicted probability.
- $C$ \= Number of classes.

For time-series regression, Mean Squared Error (MSE) is commonly used.

$$
MSE=\frac{1}{N}\sum_{i=1}^{N}(y_i-\hat y_i)^2
$$

### C. Backpropagation Through Time (BPTT)

RNNs use a special training technique called **Backpropagation Through Time (BPTT)**\.

BPTT is an extension of ordinary backpropagation designed for recurrent networks.

Since an RNN reuses the same weights at every time step, it is unfolded across time during training.

The loss gradients are propagated backward through the unfolded network.
![](../images/rnn/back_prop_time.jpg)

For example, consider a sequence of three time steps\:

```text
Forward propagation:

x1 ──► h1 ──► h2 ──► h3 ──► Prediction
       W      W      W

Backward propagation:

       ◄────── ◄────── ◄──────
        Gradients flow backward
```

The same recurrent weight matrix $W_{hh}$ is used at every time step.

Therefore, its gradients from all time steps are accumulated during training.

A simplified expression is\:

$$
\frac{\partial L}{\partial W_{hh}}
=
\sum_{t=1}^{T}
\frac{\partial L}{\partial h_t}
\frac{\partial h_t}{\partial W_{hh}}
$$

The network uses these gradients to update its parameters.

A common optimization method is Gradient Descent or Adam.

$$
W_{\text{new}}=W_{\text{old}}-\eta
\frac{\partial L}{\partial W}
$$

Where $\eta$ is the learning rate.

---

## 8. Problems with Traditional RNN

Although RNNs are useful for sequential learning, traditional RNNs suffer from some important problems.

The two major problems are\:

1. Vanishing gradient problem.
2. Exploding gradient problem.

### A. Vanishing Gradient Problem

The vanishing gradient problem occurs when gradients become extremely small during backpropagation.

As a result, earlier layers or time steps receive very small updates.

Consequently, the network struggles to learn long-term dependencies.

**Why does it happen?**

During BPTT, gradients are repeatedly multiplied by derivatives of activation functions and recurrent weight matrices.

A simplified expression is\:

$$
\frac{\partial h_T}{\partial h_1}
=
\prod_{t=2}^{T}
\frac{\partial h_t}{\partial h_{t-1}}
$$

When the magnitudes of these repeated terms are mostly smaller than 1, their product can become extremely small.

For example\:

$$
0.5\times0.5\times0.5\times0.5=0.0625
$$

After many multiplications, the gradient can approach zero.

**Effects\:**

- Difficulty learning long-term dependencies.
- Earlier time steps receive very small weight updates.
- Slow or ineffective training.
- The network tends to focus on recent inputs.

### B. Exploding Gradient Problem

The exploding gradient problem occurs when gradients become extremely large during backpropagation.

It can happen when repeated multiplication produces values whose magnitudes grow significantly.

For example\:

$$
2\times2\times2\times2=16
$$

**Effects\:**

- Very large weight updates.
- Unstable training.
- Loss may fluctuate or become extremely large.
- Model parameters may become numerically unstable.

**Solutions\:**

| Problem | Common solutions |
|--------|--------|
| Vanishing gradient | LSTM, GRU, careful initialization |
| Exploding gradient | Gradient clipping, suitable initialization, learning-rate adjustment |

Gradient clipping limits the magnitude of gradients during training.

---

# 9. Long Short-Term Memory (LSTM)

LSTM stands for **Long Short-Term Memory**\.

It is an advanced type of RNN developed to overcome the vanishing gradient problem and improve the ability to learn long-term dependencies.

A traditional RNN mainly maintains one hidden state.

LSTM introduces a separate **cell state** and three important gates\:

1. Forget gate.
2. Input gate.
3. Output gate.

These gates control what information should be removed, stored, and passed forward.
![](../images/rnn/lstm.jpg)

### A. Forget Gate

The forget gate decides which information should be removed from the previous cell state.

It uses the sigmoid activation function.

$$
f_t=\sigma(W_f[h_{t-1},x_t]+b_f)
$$

Its output ranges from 0 to 1.

- 0 means forget the information.
- 1 means retain the information.

### B. Input Gate

The input gate decides which new information should be stored in the cell state.

It has two operations.

First, it decides which information to update\:

$$
i_t=\sigma(W_i[h_{t-1},x_t]+b_i)
$$

Then it creates candidate information\:

$$
\tilde C_t=\tanh(W_c[h_{t-1},x_t]+b_c)
$$

### C. Cell State Update

The cell state is updated by combining retained previous information and selected new information.

$$
C_t=f_t*C_{t-1}+i_t*\tilde C_t
$$

Where\:

- $C_t$ \= Current cell state.
- $C_{t-1}$ \= Previous cell state.
- $f_t$ \= Forget gate output.
- $i_t$ \= Input gate output.
- $\tilde C_t$ \= Candidate cell information.

### D. Output Gate

The output gate determines which information from the cell state should be used to generate the new hidden state.

$$
o_t=\sigma(W_o[h_{t-1},x_t]+b_o)
$$

The hidden state is then calculated as\:

$$
h_t=o_t*\tanh(C_t)
$$

### Advantages of LSTM

- Better learning of long-term dependencies.
- Reduces the vanishing gradient problem.
- Can retain important information across many time steps.
- Useful for complex sequential tasks.

Applications include language modeling, speech recognition, machine translation, and time-series forecasting.

---

# 10. Gated Recurrent Unit (GRU)

GRU stands for **Gated Recurrent Unit**\.

It is another advanced RNN architecture designed to address the limitations of traditional RNNs.

GRU is similar to LSTM but has a simpler architecture.

Unlike LSTM, GRU does not maintain a separate cell state. It uses a single hidden state.

GRU has two main gates\:

1. Update gate.
2. Reset gate.
![](../images/rnn/GRU.jpg)

### A. Update Gate

The update gate decides how much information from the previous hidden state should be retained and how much new information should be incorporated.

$$
z_t=\sigma(W_z[x_t,h_{t-1}]+b_z)
$$

### B. Reset Gate

The reset gate decides how much previous information should be ignored when creating candidate information.

$$
r_t=\sigma(W_r[x_t,h_{t-1}]+b_r)
$$

### C. Candidate Hidden State

The candidate hidden state is calculated using the current input and reset-modulated previous hidden state.

$$
\tilde h_t=\tanh(W_h[x_t,r_t*h_{t-1}]+b_h)
$$

### D. Final Hidden State

The updated hidden state combines previous and candidate information.

$$
h_t=(1-z_t)*h_{t-1}+z_t*\tilde h_t
$$

This equation follows the common GRU convention in which the update gate controls how much new candidate information is incorporated.

### Advantages of GRU

- Simpler than LSTM.
- Fewer gates and parameters.
- Often faster to train.
- Handles long-term dependencies better than a basic RNN.
- Useful for sequential prediction tasks.

---

## 11. Difference Between RNN, LSTM, and GRU

| Feature | RNN | LSTM | GRU |
|--------|--------|--------|--------|
| Architecture | Simple | Complex | Moderate |
| Memory | Hidden state | Hidden + cell state | Hidden state |
| Gates | None | Three | Two |
| Long-term dependency | Weak | Strong | Strong |
| Vanishing gradient | More affected | Less affected | Less affected |
| Parameters | Fewer | More | Fewer than LSTM |
| Training speed | Often fast per step | Often slower | Often faster than LSTM |

**Key point\:** LSTM and GRU are both specialized forms of recurrent networks. They improve information flow and learning over long sequences, but they do not guarantee that vanishing gradients will never occur.

---

# 12. Bidirectional RNN (Bi-RNN)

A Bidirectional RNN processes sequential data in two directions\:

1. Forward direction: From past to future.
2. Backward direction: From future to past.

In a normal RNN, the network processes information in one direction only.

However, certain tasks require information from both previous and subsequent inputs.

For example\:

> "I went to the bank to deposit money."

The meaning of the word "bank" becomes clearer when the model considers words both before and after it.

A Bidirectional RNN has two separate recurrent layers\:

- Forward RNN.
- Backward RNN.
![](../images/rnn/bi_RNN.jpg)


Their hidden representations are combined to generate the output.

### Advantages

- Understands context from both directions.
- Useful for natural language processing.
- Improves sequence classification in many tasks.
- Provides richer contextual representations.

### Applications

- Named Entity Recognition.
- Speech recognition.
- Text classification.
- Part-of-speech tagging.

**Limitation\:** A bidirectional RNN generally needs access to the complete sequence, so it is not suitable for tasks that must make predictions using only information available up to the current time.

---

# 13. Stacked RNN

A stacked RNN is an architecture in which multiple recurrent layers are placed on top of one another.

The output sequence of one recurrent layer becomes the input sequence of the next recurrent layer.
![](../images/rnn/stacked_RNN.jpg)


### Working

- First RNN layer extracts basic sequential patterns.
- Second RNN layer learns more complex representations.
- Additional layers can learn increasingly abstract patterns.
- The final layer generates the output.

### Advantages

- Learns complex sequential patterns.
- Increases the representational capability of the model.
- Can be useful for language and speech processing.

### Limitations

- Requires more computation.
- Increases training time.
- May overfit when the dataset is small.

---

# 14. Encoder-Decoder RNN

An encoder-decoder RNN is an architecture designed to convert one sequence into another sequence.

It is commonly used in machine translation.

For example\:

```text
English: I love machine learning.

Encoder:

Processes the English sentence
          │
          ▼
  Encoded representation
          │
          ▼
Decoder:

Generates the translated sentence

Spanish: Me encanta el aprendizaje automático.
```
![](../images/rnn/encoder_decoder_RNN.jpg)

### Encoder

The encoder processes the input sequence and creates a representation of its information.

### Decoder

The decoder uses the encoded representation to generate the target sequence one element at a time.

### Applications

- Machine translation.
- Text summarization.
- Chatbots.
- Sequence generation.

Traditional encoder-decoder RNNs often use a fixed-length context vector, which can create information bottlenecks for long sequences. Attention mechanisms were introduced to help the decoder access relevant encoder states directly.

---

# 15. Applications of RNN

RNNs are widely used in applications involving sequential or time-dependent data.

| Application | How RNN is used |
|--------|--------|
| Natural Language Processing | Understands and processes text sequences |
| Speech Recognition | Converts audio sequences into text |
| Machine Translation | Translates text between languages |
| Sentiment Analysis | Identifies emotions or opinions in text |
| Time-Series Forecasting | Predicts future values from historical data |
| Music Generation | Generates sequences of musical notes |
| Video Analysis | Processes sequences of video frames |
| Weather Forecasting | Learns patterns from historical weather observations |

### Example: Time-Series Forecasting

Suppose we have daily temperature readings\:

```text
Day 1 → 20°C
Day 2 → 22°C
Day 3 → 21°C
Day 4 → 24°C
Day 5 → 25°C
```

An RNN learns patterns from historical temperature values.

It can then predict the temperature for the next day.

$$
X=[20,22,21,24,25]
$$

$$
\hat Y=RNN(X)
$$

The model output is an estimated future temperature.

---

# 16. Advantages and Disadvantages of RNN

### Advantages

1. **Sequential data processing\:** RNNs are designed to process ordered data.
2. **Memory capability\:** Hidden states retain information from previous time steps.
3. **Variable-length sequences\:** Can process sequences of different lengths, subject to the model's input and batching setup.
4. **Parameter sharing\:** The same weights are reused at different time steps, reducing the number of parameters compared with using independent layers at every time step.
5. **Wide applications\:** Useful in NLP, speech recognition, forecasting, and sequence generation.

### Disadvantages

1. **Vanishing gradients\:** Basic RNNs struggle to learn long-term dependencies.
2. **Exploding gradients\:** Can cause unstable training.
3. **Sequential computation\:** Time steps cannot generally be processed independently during the forward pass.
4. **Long training time\:** Processing long sequences can be computationally expensive.
5. **Limited long-term memory\:** Basic RNNs may lose important information from earlier time steps.
6. **Difficult optimization\:** Training deep or long recurrent networks can be challenging.

---

# 17. RNN vs ANN vs CNN vs Transformer

These architectures have different strengths and are designed for different types of problems.

| Feature | ANN | CNN | RNN | Transformer |
|--------|--------|--------|--------|--------|
| Main purpose | General learning | Spatial patterns | Sequential patterns | Relationships across sequences |
| Main mechanism | Fully connected layers | Convolution filters | Recurrent connections | Self-attention |
| Memory of previous inputs | No built-in sequential memory | No built-in sequential memory | Yes | Context through attention |
| Processing | Generally parallelizable | Highly parallelizable | Sequential across time steps | Highly parallelizable during training |
| Common applications | Classification, regression | Image processing | Text, speech, time series | NLP, vision, multimodal tasks |

An important distinction is that **RNNs process sequences sequentially**, whereas Transformers use attention mechanisms that can relate different positions in a sequence without requiring recurrent connections.

---

# 18. Implementing RNN Using Keras

Let's implement a simple RNN using TensorFlow and Keras.

We will use a many-to-one architecture for binary sequence classification.

### Step 1: Import libraries

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Embedding
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
```

### Step 2: Load the dataset

The IMDB dataset contains movie reviews labeled as positive or negative.

```python
vocab_size = 10000
max_length = 200

(x_train, y_train), (x_test, y_test) = imdb.load_data(
    num_words=vocab_size
)
```

### Step 3: Padding the sequences

Reviews have different lengths.

We use padding to ensure that all sequences have the same length.

```python
x_train = pad_sequences(
    x_train,
    maxlen=max_length
)

x_test = pad_sequences(
    x_test,
    maxlen=max_length
)
```

### Step 4: Create the RNN model

```python
model = Sequential([
    Embedding(
        input_dim=vocab_size,
        output_dim=64,
        input_length=max_length
    ),

    SimpleRNN(
        64,
        activation="tanh"
    ),

    Dense(
        1,
        activation="sigmoid"
    )
])
```

**Understanding the layers\:**

- `Embedding`\: Converts word indices into dense vectors.
- `SimpleRNN`\: Processes the embedded word sequence.
- `Dense`\: Generates a binary classification result.
- `sigmoid`\: Produces an output between 0 and 1.

### Step 5: Compile the model

```python
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
```

### Step 6: Train the model

```python
history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2
)
```

### Step 7: Evaluate the model

```python
loss, accuracy = model.evaluate(
    x_test,
    y_test
)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy)
```

This model uses a traditional `SimpleRNN` layer. Its purpose is to demonstrate the basic RNN workflow, not to guarantee the best accuracy on sentiment classification.

**Note\:** In newer Keras versions, the `Embedding` layer can infer the sequence length from its input, so `input_length` may be omitted.

---

# 19. Implementing RNN Using PyTorch

The following example demonstrates the basic architecture of an RNN using PyTorch.

```python
import torch
import torch.nn as nn

class RNNModel(nn.Module):

    def __init__(self, input_size, hidden_size, output_size):
        super(RNNModel, self).__init__()

        self.hidden_size = hidden_size

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):

        # Initialize hidden state
        h0 = torch.zeros(
            1,
            x.size(0),
            self.hidden_size
        ).to(x.device)

        # RNN forward propagation
        out, hn = self.rnn(x, h0)

        # Select final time-step output
        out = out[:, -1, :]

        # Fully connected layer
        out = self.fc(out)

        return out
```

### Create the model

```python
input_size = 10
hidden_size = 64
output_size = 1

model = RNNModel(
    input_size,
    hidden_size,
    output_size
)

print(model)
```

### Understanding the input shape

With `batch_first=True`, the RNN expects\:

$$
(batch\_size,\ sequence\_length,\ input\_size)
$$

For example\:

```python
x = torch.randn(32, 20, 10)

output = model(x)

print(output.shape)
```

Output shape\:

```text
torch.Size([32, 1])
```

Here\:

- 32 = Number of sequences in the batch.
- 20 = Number of time steps.
- 10 = Number of features at each time step.
- 64 = Number of hidden units.

---

# 20. Important RNN Terminology

| Term | Meaning |
|--------|--------|
| Time step | One position in a sequential input |
| Hidden state | Internal representation carrying information from previous steps |
| Recurrent connection | Connection carrying hidden information across time |
| Sequence length | Number of elements in a sequence |
| BPTT | Backpropagation technique used for recurrent networks |
| Long-term dependency | Relationship between elements far apart in a sequence |
| Vanishing gradient | Gradients become extremely small |
| Exploding gradient | Gradients become extremely large |
| LSTM | Long Short-Term Memory network |
| GRU | Gated Recurrent Unit |
| Bidirectional RNN | RNN that processes sequences in both directions |

---

## 21. Important Exam Questions

These are useful questions to prepare after studying RNNs.

1. What is a Recurrent Neural Network? Explain its architecture and working mechanism with a diagram.
2. Explain the role of hidden states in RNN.
3. Explain the different types of RNN architectures with examples.
4. What is Backpropagation Through Time? Explain the training process of RNN.
5. Explain the vanishing and exploding gradient problems in RNN.
6. What is LSTM? Explain its architecture and the functions of its three gates.
7. Explain GRU architecture with its working mechanism.
8. Differentiate between RNN, LSTM, and GRU.
9. Explain Bidirectional RNN and Stacked RNN.
10. Discuss the advantages, disadvantages, and applications of RNN.

## 22. Final Summary

**Evolution of recurrent neural networks**

1. **Traditional RNN**
   
   Processes sequential data and maintains information using hidden states.
2. **LSTM**
   
   Introduces a cell state and three gates to control information flow and learn longer dependencies.
3. **GRU**
   
   Uses update and reset gates with a simpler architecture than LSTM.
4. **Bidirectional RNN**
   
   Processes information in both forward and backward directions.
5. **Encoder-Decoder RNN**
   
   Converts an input sequence into an output sequence.

**The most important concept to understand\:** A traditional RNN uses its previous hidden state along with the current input to calculate the next hidden state. This allows it to learn sequential relationships. However, because of vanishing and exploding gradients, basic RNNs struggle with long sequences. LSTM and GRU improve this behavior through gating mechanisms.

