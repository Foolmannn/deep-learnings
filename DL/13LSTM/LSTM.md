# Long Short-Term Memory (LSTM) in Deep Learning

https://colah.github.io/posts/2015-08-Understanding-LSTMs/

## 1. Introduction to LSTM

**Long Short-Term Memory (LSTM)** is a special type of Recurrent Neural Network (RNN) designed to overcome the limitations of traditional RNNs, particularly the **vanishing gradient problem**\.

Traditional RNNs are effective at processing sequential data, but they struggle to remember information from earlier time steps when sequences become long.

For example, consider the sentence\:

*"I grew up in Nepal. I speak fluent Nepali. I can understand and communicate in \_\_\_\_\_\_\."*

To predict the correct word, the network needs to remember information from the beginning of the sentence.

A traditional RNN may struggle to retain this long-term information. LSTM solves this problem using a special memory mechanism called the **Cell State** and three controlling gates.

LSTM was introduced by Sepp Hochreiter and Jürgen Schmidhuber in 1997.

### Key characteristics

- LSTM is a type of RNN.
- It is designed to learn long-term dependencies.
- It uses memory cells to store information.
- It uses three gates to control information flow.
- It reduces the vanishing gradient problem.
- It is suitable for sequential and time-series data.

---

## 2. Why Do We Need LSTM?

Before understanding LSTM, we need to understand the problems associated with traditional RNNs.

### Problems in Traditional RNN

**1\. Vanishing Gradient Problem**

- During backpropagation through time, gradients are repeatedly multiplied.
- When these gradients become very small, the network cannot effectively update earlier weights.
- Consequently, it becomes difficult to learn long-term dependencies.

**2\. Difficulty in Remembering Long-Term Information**

- Traditional RNNs mainly maintain information through their hidden states.
- As new information arrives, older information may gradually disappear.
- They struggle to connect information from distant time steps.

**3\. Short-Term Memory Limitation**

- Traditional RNNs generally perform better when relevant information is close to the current time step.
- They may fail when important information appears much earlier in a sequence.

### How LSTM solves these problems

LSTM introduces\:

1. **Cell State\:** A long-term memory pathway that carries information across time steps.
2. **Forget Gate\:** Decides what information should be removed from memory.
3. **Input Gate\:** Decides what new information should be stored.
4. **Output Gate\:** Decides what information should be sent as output.

These mechanisms allow LSTM to selectively remember, update, and forget information.

---

## 3. Architecture of LSTM

LSTM has a more complex architecture than a traditional RNN.

Each LSTM cell receives three important inputs\:

- $x_t$\: Current input.
- $h_{t-1}$\: Previous hidden state.
- $C_{t-1}$\: Previous cell state.

It produces two important outputs\:

- $h_t$\: Current hidden state.
- $C_t$\: Current cell state.

The internal architecture consists of three gates and a cell state.

![](../images/lstm/lstm.jpg)

### Main components of LSTM

| Component | Function |
|--------|--------|
| Cell State | Maintains long-term memory |
| Forget Gate | Removes unnecessary information |
| Input Gate | Adds new information |
| Output Gate | Controls the current output |
| Hidden State | Carries short-term information |

Let's understand each component in detail.

---

## 4. Cell State (Long-Term Memory)

The **Cell State** is one of the most important components of LSTM.

It acts as a memory pathway that carries information from one time step to another.

It is represented by\:

$$
C_t
$$

Where\:

- $C_t$ \= Current cell state.
- $C_{t-1}$ \= Previous cell state.

### Functions of Cell State

1. Stores important information from previous time steps.
2. Carries information over long sequences.
3. Allows information to pass through the network with fewer transformations.
4. Helps reduce the vanishing gradient problem.
5. Allows the network to retain relevant information for future predictions.

### Working

The cell state is updated using two main operations\:

- Removing unnecessary information through the forget gate.
- Adding useful new information through the input gate.

The final cell state is calculated as\:

$$
C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t
$$

Where\:

- $f_t$ \= Forget gate output.
- $i_t$ \= Input gate output.
- $\tilde{C}_t$ \= Candidate cell state.
- $C_{t-1}$ \= Previous cell state.
- $\odot$ \= Element-wise multiplication.

We will understand this equation after studying the gates.

---

## 5. Gates in LSTM

Gates are neural network components that control the flow of information inside an LSTM cell.

LSTM contains three main gates\:

1. Forget Gate
2. Input Gate
3. Output Gate

The gates generally use the sigmoid activation function to generate values between 0 and 1.

$$
\sigma(x)=\frac{1}{1+e^{-x}}
$$

Interpretation\:

- Output 0: Completely block information.
- Output 1: Completely allow information.
- Output 0.5: Partially allow information.

### 5.1 Forget Gate

The **Forget Gate** determines which information from the previous cell state should be retained and which information should be discarded.

It decides what the network should forget.

![](../images/lstm/forgot_gate.jpg)

#### Working

The forget gate takes two inputs\:

- Current input $x_t$\.
- Previous hidden state $h_{t-1}$\.

These inputs are concatenated and passed through a sigmoid activation function.

#### Mathematical equation

$$
f_t=\sigma(W_f[h_{t-1},x_t]+b_f)
$$

Where\:

- $f_t$ \= Forget gate output.
- $W_f$ \= Forget gate weight matrix.
- $b_f$ \= Forget gate bias.
- $h_{t-1}$ \= Previous hidden state.
- $x_t$ \= Current input.

The forget gate output is multiplied by the previous cell state\:

$$
f_t\odot C_{t-1}
$$

#### Example

Suppose the previous cell state contains\:

- Information about a person's old location.
- Information about their current profession.
- Information about their language.

If the current task requires predicting their language, the LSTM may forget irrelevant location information while retaining language-related information.

**Important\:** The forget gate does not independently erase an entire memory. It controls how much of each memory component is retained.

---

### 5.2 Input Gate

The **Input Gate** determines what new information should be stored in the cell state.

It decides which information is important enough to add to memory.
![](../images/lstm/input_gate.jpg)

The input gate has two main operations\:

**A. Input Gate Activation**

The sigmoid function determines how much new information should be stored.

$$
i_t=\sigma(W_i[h_{t-1},x_t]+b_i)
$$

**B. Candidate Cell State**

A tanh activation function generates candidate information that can be added to the memory.

$$
\tilde{C}_t=\tanh(W_c[h_{t-1},x_t]+b_c)
$$

Where\:

- $i_t$ \= Input gate output.
- $\tilde{C}_t$ \= Candidate cell state.
- $W_i,W_c$ \= Weight matrices.
- $b_i,b_c$ \= Bias terms.

The candidate information is multiplied by the input gate\:

$$
i_t\odot\tilde{C}_t
$$

This determines how much new information is added to the cell state.

#### Example

Suppose an LSTM is processing\:

*"I am studying Deep Learning."*

When it encounters the word "Deep Learning", the input gate may allow important information about the subject to be stored in memory.

---

### 5.3 Cell State Update

After the forget gate and input gate perform their operations, the LSTM updates its cell state.

The equation is\:

$$
\boxed{C_t=f_t\odot C_{t-1}+i_t\odot\tilde{C}_t}
$$

It consists of two parts\:

1. $f_t\odot C_{t-1}$\: Retains useful previous information.
2. $i_t\odot\tilde{C}_t$\: Adds useful new information.

The addition combines old retained memory with new candidate information.

#### Numerical example

Suppose\:

$$
C_{t-1}=0.8
$$

$$
f_t=0.5
$$

$$
i_t=0.7
$$

$$
\tilde C_t=0.6
$$

Then\:

$$
C_t=(0.5\times0.8)+(0.7\times0.6)
$$

$$
C_t=0.4+0.42
$$

$$
\boxed{C_t=0.82}
$$

Therefore, the updated cell state is 0.82.

---

### 5.4 Output Gate

The **Output Gate** determines what information from the updated cell state should be exposed as the current hidden state.

It controls the output of the LSTM cell.
![](../images/lstm/op_gate.jpg)

#### Working

The output gate has two main operations.

**A. Calculate Output Gate Value**

$$
o_t=\sigma(W_o[h_{t-1},x_t]+b_o)
$$

This determines how much information should be exposed.

**B. Calculate New Hidden State**

The updated cell state is passed through the tanh activation function\:

$$
\tanh(C_t)
$$

Then it is multiplied by the output gate\:

$$
\boxed{h_t=o_t\odot\tanh(C_t)}
$$

Where\:

- $o_t$ \= Output gate.
- $C_t$ \= Updated cell state.
- $h_t$ \= Current hidden state.

#### Example

Suppose the LSTM has stored information about a sentence in its cell state.

When predicting the next word, the output gate decides which parts of that stored information should be used to generate the prediction.

---

## 6. Complete Mathematical Equations of LSTM

The following equations represent the complete working of a standard LSTM cell.

| Step | Component | Mathematical equation |
|--------|--------|--------|
| 1 | Forget Gate | $f_t=\sigma(W_f[h_{t-1},x_t]+b_f)$ |
| 2 | Input Gate | $i_t=\sigma(W_i[h_{t-1},x_t]+b_i)$ |
| 3 | Candidate State | $\tilde C_t=\tanh(W_c[h_{t-1},x_t]+b_c)$ |
| 4 | Cell State | $C_t=f_t\odot C_{t-1}+i_t\odot\tilde C_t$ |
| 5 | Output Gate | $o_t=\sigma(W_o[h_{t-1},x_t]+b_o)$ |
| 6 | Hidden State | $h_t=o_t\odot\tanh(C_t)$ |

**Remember these six equations for examinations.** They describe the complete mathematical operation of LSTM.

---

## 7. Step-by-Step Working of LSTM

Let's understand the complete working process.
![](../images/lstm/working_lstm.jpg)

**Step 1: Receive Input**

The LSTM receives\:

- Current input $x_t$\.
- Previous hidden state $h_{t-1}$\.
- Previous cell state $C_{t-1}$\.

**Step 2: Forget Unnecessary Information**

The forget gate decides which information from the previous cell state should be retained or discarded.

**Step 3: Select New Information**

The input gate decides which new information should be added to the memory.

**Step 4: Generate Candidate Memory**

The tanh activation generates new candidate information.

**Step 5: Update Cell State**

The LSTM combines retained previous memory with selected new information.

**Step 6: Generate Output**

The output gate decides which information from the updated cell state should be exposed.

**Step 7: Update Hidden State**

The LSTM calculates the new hidden state, which is passed to the next time step.

The process repeats for every element in the sequence.

---

## 8. LSTM Architecture Across Multiple Time Steps

An LSTM network consists of multiple LSTM cells connected sequentially.

Each cell processes one element of the input sequence.

![](../images/lstm/lstm_across_tiime.jpg)

For example, consider the sentence\:

*"I love studying deep learning."*

The network processes the sentence as follows\:

| Time step | Input | Operation |
|--------|--------|--------|
| $t_1$ | I | Processes the first word |
| $t_2$ | love | Updates memory |
| $t_3$ | studying | Retains relevant context |
| $t_4$ | deep | Updates contextual information |
| $t_5$ | learning | Produces contextual output |

At each time step\:

$$
(h_t,C_t)=LSTM(x_t,h_{t-1},C_{t-1})
$$

The final hidden state can be used for classification, prediction, or other tasks.

---

## 9. LSTM Activation Functions

LSTM mainly uses two activation functions.

### A. Sigmoid Activation

$$
\sigma(x)=\frac{1}{1+e^{-x}}
$$

**Characteristics\:**

- Output ranges between 0 and 1.
- Controls information flow.
- Used in forget, input, and output gates.
- Determines how much information passes through a gate.

### B. Tanh Activation

$$
\tanh(x)=\frac{e^x-e^{-x}}{e^x+e^{-x}}
$$

**Characteristics\:**

- Output ranges between -1 and +1.
- Used to generate candidate cell-state values.
- Used to transform the updated cell state before producing the hidden state.
- Helps represent positive and negative information.

| Sigmoid | Tanh |
|--------|--------|
| Range: 0 to 1 | Range: -1 to +1 |
| Controls information flow | Generates candidate values |
| Used in three gates | Used in candidate and output calculations |

---

## 10. Types of LSTM

There are several LSTM architectures designed for different sequential learning tasks.

### 10.1 Vanilla LSTM
![](../images/lstm/vanilla_lstm.jpg)

- Basic LSTM architecture.
- Contains one LSTM layer.
- Uses standard forget, input, and output gates.
- Suitable for general sequential data processing.

### 10.2 Stacked LSTM
![](../images/lstm/stacked_lstm.jpg)

- Contains multiple LSTM layers stacked on top of one another.
- Output from one LSTM layer becomes input to the next layer.
- Learns more complex and hierarchical sequence patterns.
- Requires more computational resources.

### 10.3 Bidirectional LSTM (BiLSTM)
![](../images/lstm/biLSTM.jpg)

A Bidirectional LSTM processes sequence data in two directions\:

1. Forward direction: Processes data from beginning to end.
2. Backward direction: Processes data from end to beginning.

Both outputs are combined to produce the final representation.

**Advantages\:**

- Captures past and future context.
- Provides better contextual understanding.
- Useful in text classification, named entity recognition, and speech recognition.

**Example\:**

In the sentence "He went to the bank to deposit money", understanding the word "bank" benefits from considering words on both sides.

### 10.4 Encoder-Decoder LSTM (Seq2Seq)

![](../images/lstm/encoderLSTM.jpg)

Encoder-Decoder LSTM is used to transform one sequence into another sequence.

It contains two main components\:

**Encoder\:**

- Reads and processes the input sequence.
- Generates a contextual representation.

**Decoder\:**

- Uses the encoder representation.
- Generates the output sequence step by step.

Applications\:

- Machine translation.
- Text summarization.
- Conversational systems.
- Sequence generation.

---

## 11. LSTM vs Traditional RNN

This is an important examination question.

| Basis | Traditional RNN | LSTM |
|--------|--------|--------|
| Architecture | Simple recurrent structure | Complex gated structure |
| Memory | Mainly hidden state | Cell state and hidden state |
| Gates | No gates | Three main gates |
| Long-term dependency | Difficult to learn | Better at learning |
| Vanishing gradient | More susceptible | Reduced, not completely eliminated |
| Computation | Less computationally expensive | More computationally expensive |
| Parameters | Fewer | More |
| Training | Generally faster per time step | Generally slower per time step |
| Applications | Simple sequence processing | Long-term sequence processing |

**Conclusion\:** LSTM is an improved recurrent architecture that handles long-term dependencies more effectively than traditional RNNs.

---

## 12. Advantages of LSTM

1. **Long-Term Memory\:** Can retain important information over long sequences.
2. **Reduces Vanishing Gradients\:** Its cell-state pathway helps gradients propagate across time.
3. **Selective Memory\:** Gates control what information is remembered, updated, or forgotten.
4. **Sequential Learning\:** Effective for processing sequential and time-series data.
5. **Flexible Architecture\:** Can be used in stacked, bidirectional, and encoder-decoder configurations.
6. **Context Understanding\:** Can learn relationships between different elements in a sequence.

## 13. Disadvantages of LSTM

1. **Complex Architecture\:** More complicated than traditional RNNs.
2. **Computational Cost\:** Requires more calculations because of multiple gates.
3. **Training Time\:** Can take longer to train than simple RNNs.
4. **Memory Requirements\:** Requires additional memory for gate activations and cell states.
5. **Sequential Processing\:** Time steps are generally processed sequentially, limiting parallelization across time.
6. **Not a Complete Solution\:** It can still experience vanishing gradients and may struggle with extremely long sequences.

---

## 14. Applications of LSTM

**1\. Natural Language Processing**

- Text generation
- Language modeling
- Sentiment analysis

**2\. Speech Recognition**

- Speech-to-text
- Voice recognition
- Audio sequence modeling

**3\. Financial Forecasting**

- Stock prediction
- Market trend analysis
- Price forecasting

**4\. Weather Forecasting**

- Temperature prediction
- Rainfall forecasting
- Weather pattern analysis

**5\. Human Activity Recognition**

- Movement recognition
- Sensor data analysis
- Activity classification

**6\. Machine Translation**

- Language conversion
- Sequence-to-sequence learning
- Text generation

---

# 15. Implementation of LSTM Using Keras

Let's implement an LSTM model using TensorFlow and Keras.

### Example: LSTM for Sequence Classification

Suppose we want to classify sequential data into two classes.

### Step 1: Import Libraries

```python
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
```

### Step 2: Generate Sample Dataset

```python
# 1000 samples
# 10 time steps
# 5 features per time step

X = np.random.rand(1000, 10, 5)

# Binary classification labels
y = np.random.randint(0, 2, 1000)
```

Input shape\:

```python
(samples, time_steps, features)

(1000, 10, 5)
```

### Step 3: Build LSTM Model

```python
model = Sequential([
    LSTM(64, input_shape=(10, 5)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])
```

Explanation\:

- `LSTM(64)`\: Creates an LSTM layer with 64 units.
- `input_shape=(10, 5)`\: 10 time steps and 5 features.
- `Dropout(0.2)`\: Randomly drops 20% of units during training.
- `Dense(32)`\: Fully connected layer.
- `Dense(1)`\: Produces binary classification output.

### Step 4: Compile Model

```python
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
```

### Step 5: Train Model

```python
history = model.fit(
    X,
    y,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)
```

### Step 6: Evaluate Model

```python
loss, accuracy = model.evaluate(X, y)

print("Loss:", loss)
print("Accuracy:", accuracy)
```

### Step 7: Make Prediction

```python
prediction = model.predict(X[:1])

print(prediction)
```

Note: This uses randomly generated labels and is intended to demonstrate the implementation, not to train a meaningful classifier.

---

## 16. Important LSTM Parameters in Keras

| Parameter | Description |
|--------|--------|
| `units` | Number of LSTM memory units |
| `activation` | Activation for candidate state; default is tanh |
| `recurrent_activation` | Activation for recurrent gates; default is sigmoid |
| `return_sequences` | Returns output at every time step |
| `return_state` | Returns final hidden and cell states |
| `dropout` | Dropout applied to input transformations |
| `recurrent_dropout` | Dropout applied to recurrent transformations |
| `stateful` | Carries states between batches under specific batch-order conditions |

### Understanding return\_sequences

This is especially important when building stacked LSTM networks.

**When return\_sequences=False\:**

```python
LSTM(64, return_sequences=False)
```

Returns only the final output of the sequence.

Output shape\:

```python
(batch_size, 64)
```

**When return\_sequences=True\:**

```python
LSTM(64, return_sequences=True)
```

Returns output for every time step.

Output shape\:

```python
(batch_size, time_steps, 64)
```

Example of stacked LSTM\:

```python
model = Sequential([
    LSTM(64, return_sequences=True,
         input_shape=(20, 5)),

    LSTM(32),

    Dense(1, activation='sigmoid')
])
```

The first LSTM returns all time-step outputs so the second LSTM can process the entire sequence.

---

# 17. LSTM vs GRU

GRU (Gated Recurrent Unit) is another gated RNN architecture developed to address the limitations of traditional RNNs.

It is simpler than LSTM because it uses two gates instead of three main gates.

| Basis | LSTM | GRU |
|--------|--------|--------|
| Full form | Long Short-Term Memory | Gated Recurrent Unit |
| Gates | 3 | 2 |
| Gates used | Forget, Input, Output | Update, Reset |
| Memory | Separate cell and hidden states | Combined state |
| Parameters | More | Fewer |
| Architecture | More complex | Simpler |
| Training | Often more computationally expensive | Often computationally cheaper |
| Performance | Can perform well on long dependencies | Can perform similarly, sometimes better |
| Speed | Generally slower | Generally faster |

### Main difference in architecture

**LSTM**

- Three main gates.
- Separate cell state.
- Separate hidden state.
![](../images/rnn/lstm.jpg)
**GRU**

- Two gates.
- No separate cell state.
- Single hidden-state pathway.
![](../images/rnn/GRU.jpg)

---

## 19. Quick Revision Cheatsheet

## LSTM at a glance

(Most important concepts)

**Definition\:** A special type of RNN designed to learn long-term dependencies using memory cells and gates.

**Three gates\:**

- Forget Gate → What to forget.
- Input Gate → What to store.
- Output Gate → What to output.

**Two states\:**

- Cell State $C_t$ → Long-term memory.
- Hidden State $h_t$ → Current output / short-term representation.

---

**Six important equations**

$$
f_t=\sigma(W_f[h_{t-1},x_t]+b_f)
$$

$$
i_t=\sigma(W_i[h_{t-1},x_t]+b_i)
$$

$$
\tilde C_t=\tanh(W_c[h_{t-1},x_t]+b_c)
$$

$$
C_t=f_t\odot C_{t-1}+i_t\odot\tilde C_t
$$

$$
o_t=\sigma(W_o[h_{t-1},x_t]+b_o)
$$

$$
h_t=o_t\odot\tanh(C_t)
$$

---

**Activation functions**

- Sigmoid → 0 to 1.
- Tanh → -1 to +1.

**Types\:** Vanilla, Stacked, Bidirectional, Encoder-Decoder.

**Applications\:** NLP, speech recognition, time-series forecasting, translation.

**Main advantage\:** Better learning of long-term dependencies.

**Main disadvantage\:** Complex architecture and higher computational cost.

## 20. Final Concept to Remember

The easiest way to understand LSTM is to think of it as a smart memory system\:

- **Forget Gate\:** Decides what old information is no longer useful.
- **Input Gate\:** Decides what new information is important.
- **Cell State\:** Stores and carries the important information.
- **Output Gate\:** Decides what information should be exposed.
- **Hidden State\:** Passes the current representation to the next time step.

Unlike traditional RNNs, which update their hidden state directly, LSTM has a dedicated cell-state pathway that allows information to flow across many time steps with controlled updates.

This is why LSTM is particularly useful for learning long-term relationships in sequential data.

---
