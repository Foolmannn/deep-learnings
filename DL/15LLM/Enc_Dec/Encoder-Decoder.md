
https://arxiv.org/pdf/1409.3215

# Encoder–Decoder Architecture in Deep Learning (Detailed Notes)

The **Encoder–Decoder architecture** is one of the fundamental architectures in Deep Learning, particularly in Natural Language Processing (NLP), Computer Vision, Speech Recognition, and Sequence-to-Sequence (Seq2Seq) learning.

It is primarily designed to solve problems where the input and output have different representations, lengths, or structures.

Examples\:

- Machine translation (English → Nepali).
- Text summarization (Long document → Short summary).
- Question answering (Question → Answer).
- Speech recognition (Audio → Text).
- Image captioning (Image → Text).
- Chatbots (User message → Response).

## 1. What is Encoder–Decoder Architecture?

Encoder–Decoder is a neural network architecture consisting of two major components\:

1. **Encoder\:** Processes the input data and converts it into a meaningful numerical representation (context representation).
2. **Decoder\:** Takes the encoded representation and generates the desired output.

The encoder understands the input, while the decoder uses that understanding to produce an output.

![](../images/llm/Encoder_Decoder/seq2seq.jpg)

### General working

$$
Input \rightarrow Encoder \rightarrow Context
\rightarrow Decoder \rightarrow Output
$$

For example, consider machine translation\:

- Input: "I love machine learning."
- Encoder: Processes the complete English sentence.
- Context: Numerical representation of the sentence.
- Decoder: Generates the translated sentence.
- Output: "मलाई मेसिन लर्निङ मन पर्छ।"

### Mathematical representation

Let the input sequence be\:

$$
X=(x_1,x_2,\ldots,x_T)
$$

The encoder generates hidden representations\:

$$
h_t=f_{\text{enc}}(x_t,h_{t-1})
$$

The final encoded representation is\:

$$
C=h_T
$$

The decoder generates output tokens\:

$$
s_t=f_{\text{dec}}(y_{t-1},s_{t-1},C)
$$

The probability of the next output token is\:

$$
P(y_t|y_1,\ldots,y_{t-1},X)
=Softmax(W_os_t+b_o)
$$

Where\:

- $x_t$\: Input token at time step $t$\.
- $h_t$\: Encoder hidden state.
- $C$\: Context vector.
- $y_t$\: Output token.
- $s_t$\: Decoder hidden state.
- $W_o,b_o$\: Output layer parameters.

---

# 2. Encoder

The encoder is responsible for understanding and representing the input sequence.

It takes raw input data, processes it through neural network layers, and generates a compressed representation containing useful information.

In NLP, the input is generally converted into tokens and then embeddings before being passed to the encoder.

### Working of an encoder

![](../images/llm/Encoder_Decoder/encoder.jpg)

Consider the input sentence\:

"Deep learning is interesting."

**Step 1: Tokenization**

$$
X=[Deep,learning,is,interesting]
$$

**Step 2: Embedding**

Each word is converted into a dense numerical vector.

For example\:

$$
Deep \rightarrow [0.2,0.5,0.1]
$$

$$
Learning \rightarrow [0.4,0.3,0.8]
$$

These vectors represent words in a continuous numerical space.

**Step 3: Sequential processing**

The encoder processes each embedding sequentially using an RNN, LSTM, or GRU.

For a basic RNN\:

$$
h_t=\tanh(W_xx_t+W_hh_{t-1}+b)
$$

At each time step\:

- Receives the current input.
- Receives the previous hidden state.
- Combines the information.
- Generates a new hidden state.

**Step 4: Context generation**

After processing the complete input sequence, the encoder produces a context representation.

In a basic Seq2Seq architecture\:

$$
C=h_T
$$

This context vector is passed to the decoder.

### What does the encoder learn?

The encoder learns useful patterns and relationships in the input, such as\:

- Word meanings and semantic relationships.
- Word order and sentence structure.
- Contextual information.
- Dependencies between words.
- Important information required for output generation.

The encoder does not explicitly understand language like a human. It learns numerical representations through training.

---

# 3. Decoder

The decoder is responsible for generating the output sequence using the information provided by the encoder.

Unlike the encoder, which processes the input sequence, the decoder generates the output one token at a time.
![](../images/llm/Encoder_Decoder/decoder.jpg)

### Working of a decoder

Suppose the encoder receives\:

"How are you?"

The decoder needs to generate\:

"तिमीलाई कस्तो छ?"

**Step 1: Initial state**

The decoder receives the context vector from the encoder.

$$
s_0=C
$$

In practice, a transformation may be applied to the encoder state to initialize the decoder.

**Step 2: Start token**

The decoder receives a special start-of-sequence token\:

$$
y_0=\langle SOS\rangle
$$

**Step 3: Generate the first word**

The decoder uses\:

- Previous output token.
- Previous decoder hidden state.
- Context vector.

$$
s_1=f(y_0,s_0,C)
$$

Then the output layer predicts the next word\:

$$
P(y_1)=Softmax(W_os_1+b_o)
$$

Suppose the predicted word is "तिमीलाई".

**Step 4: Generate the next word**

The previously generated word is fed back into the decoder.

$$
s_2=f(y_1,s_1,C)
$$

The decoder predicts "कस्तो".

**Step 5: Continue generation**

The process continues\:

$$
\langle SOS\rangle
\rightarrow तिमीलाई
\rightarrow कस्तो
\rightarrow छ
\rightarrow \langle EOS\rangle
$$

The decoder stops when it generates the End-of-Sequence token.

### Important point

The decoder is autoregressive.

This means the prediction of the current token depends on previously generated tokens.

$$
P(Y|X)=\prod_{t=1}^{T}
P(y_t|y_{<t},X)
$$

Where $y_{<t}$ represents all previously generated output tokens.

---

# 4. Types of Encoder–Decoder Architecture

Encoder–Decoder architectures can be implemented using different neural network structures.

## A. RNN-based Encoder–Decoder

![](../images/llm/Encoder_Decoder/encoder-decoder-architecture.jpg)

This is the traditional Seq2Seq architecture.

Both encoder and decoder use simple Recurrent Neural Networks.

**Working\:**

1. Encoder processes the input sequentially.
2. Encoder generates the final hidden state.
3. Final hidden state is transferred to the decoder.
4. Decoder generates output sequentially.

**Advantages\:**

- Simple architecture.
- Suitable for understanding Seq2Seq concepts.
- Requires relatively fewer computational resources.

**Limitations\:**

- Vanishing gradient problem.
- Difficulty remembering long-term dependencies.
- Fixed-size context vector creates an information bottleneck.
- Performance decreases with long input sequences.

## B. LSTM-based Encoder–Decoder

![](../images/llm/Encoder_Decoder/lstm-enc-dec-architecture.jpg)

LSTM-based Encoder–Decoder uses Long Short-Term Memory networks instead of simple RNNs.

LSTM contains three major gates\:

1. Forget gate.
2. Input gate.
3. Output gate.

It also maintains\:

- Cell state $C_t$\.
- Hidden state $h_t$\.

### Working

The encoder processes the input using LSTM cells.

At the final time step, it generates\:

$$
(h_T,C_T)
$$

These states initialize the decoder.

The decoder uses its own LSTM cells to generate output tokens.

**Advantages\:**

- Better long-term dependency learning.
- Reduces vanishing gradient problems.
- More effective for longer sequences than simple RNNs.

**Limitations\:**

- Computationally expensive.
- Sequential processing limits parallelization.
- Still suffers from the fixed context vector bottleneck in basic Seq2Seq.

## C. GRU-based Encoder–Decoder

![](../images/llm/Encoder_Decoder/gru-enc-dec-architecture.jpg)

GRU (Gated Recurrent Unit) is another recurrent architecture used in Encoder–Decoder systems.

Unlike LSTM, GRU has two main gates\:

1. Update gate.
2. Reset gate.

GRU combines the memory and hidden state into a single hidden state.

### Working

1. Encoder processes input tokens using GRU.
2. Final hidden state is generated.
3. Hidden state initializes the decoder.
4. Decoder generates output tokens one by one.

**Advantages\:**

- Fewer parameters than LSTM in typical configurations.
- Computationally efficient.
- Handles sequential dependencies effectively.

**Limitations\:**

- Fixed context vector bottleneck in basic Seq2Seq.
- Still processes sequences sequentially.

### Comparison

| Feature | RNN | LSTM | GRU |
|--------|--------|--------|--------|
| Gates | None | 3 | 2 |
| Memory | Hidden state | Cell + hidden | Hidden state |
| Long-term dependency | Weak | Strong | Strong |
| Complexity | Low | High | Medium |
| Training speed | Generally fast | Slower | Often faster than LSTM |

---

# 5. The Context Vector Bottleneck Problem

One of the major limitations of the traditional Encoder–Decoder architecture is the **fixed-length context vector bottleneck**\.

In a basic Seq2Seq architecture, the entire input sequence must be compressed into a single context vector.

Consider a short sentence\:

"How are you?"

The encoder can relatively easily capture its important information in a fixed-size vector.

However, consider a long paragraph containing 100 words.

The encoder must compress all the information into the same fixed-size context vector.

This creates a problem.

### Why is it a problem?

- Important information may be lost.
- Long-distance relationships become difficult to preserve.
- Decoder may not receive sufficient information.
- Translation quality can decrease as input length increases.

### Solution: Attention Mechanism

The Attention Mechanism was introduced to overcome this limitation.

Instead of forcing the decoder to depend only on the final encoder state, attention allows the decoder to access all encoder hidden states.

![](../images/llm/Encoder_Decoder/attention-in-enc-dec.jpg)

### How does attention work?

Suppose the encoder generates\:

$$
H=[h_1,h_2,h_3,h_4]
$$

When generating an output word, the decoder calculates how relevant each encoder hidden state is.

**Step 1: Calculate attention scores**

$$
e_{t,i}=score(s_{t-1},h_i)
$$

This measures how relevant the encoder state $h_i$ is to the current decoder state.

**Step 2: Calculate attention weights**

$$
\alpha_{t,i}=
\frac{\exp(e_{t,i})}
{\sum_j\exp(e_{t,j})}
$$

Softmax converts the scores into probabilities.

**Step 3: Generate context vector**

$$
c_t=\sum_i\alpha_{t,i}h_i
$$

The decoder now receives a different context vector at each output step.

**Step 4: Generate output**

The decoder combines the new context vector and its previous state to generate the next token.

### Example

Suppose we translate\:

"Ram eats an apple."

When generating the translated word corresponding to "apple", the attention mechanism can assign greater weight to the encoder representation of "apple".

It can focus on relevant input information rather than relying entirely on a compressed representation of the whole sentence.

---

# 6. Training Encoder–Decoder Networks

Encoder–Decoder networks are generally trained using supervised learning when input-output pairs are available.

For example\:

| Input | Target output |
|--------|--------|
| Hello | नमस्ते |
| How are you? | तिमीलाई कस्तो छ? |
| Good morning | शुभ प्रभात |

The training process involves the following steps.

### Step 1: Prepare training data

Create pairs of input and output sequences.

### Step 2: Tokenization

Convert text into numerical token IDs.

### Step 3: Encoder forward propagation

Pass input tokens through the encoder.

$$
H=Encoder(X)
$$

### Step 4: Decoder forward propagation

Pass the encoded information and decoder inputs through the decoder.

$$
\hat{Y}=Decoder(H,Y_{\text{input}})
$$

### Step 5: Calculate loss

Compare predicted output with the actual target.

For sequence generation, categorical cross-entropy is commonly used.

$$
L=-\sum_{t=1}^{T}\log P(y_t|y_{<t},X)
$$

Padding tokens are usually excluded from the loss calculation.

### Step 6: Backpropagation

Calculate gradients of the loss with respect to the model parameters.

Gradients flow through the decoder and encoder.

$$
\frac{\partial L}{\partial W}
$$

### Step 7: Update weights

An optimizer such as Adam updates the model parameters.

$$
W_{new}=W_{old}-\eta\nabla_W L
$$

The process repeats over multiple batches and epochs.

---

# 7. Teacher Forcing

Teacher Forcing is a training technique commonly used in Encoder–Decoder models.

Normally, the decoder takes its previous predicted token as the next input.

However, during training, its predictions may be incorrect, causing errors to accumulate.

Teacher forcing solves this by feeding the actual previous target token instead of the predicted token.

### Without Teacher Forcing

Suppose the actual output is\:

$$
I \rightarrow\ love \rightarrow AI
$$

But the model predicts\:

$$
I \rightarrow like \rightarrow AI
$$

The next decoder input becomes `like`, which can cause subsequent predictions to diverge.

### With Teacher Forcing

During training, the decoder receives the correct previous target token\:

| Time step | Decoder input | Expected output |
|--------|--------|--------|
| 1 | SOS | I |
| 2 | I | love |
| 3 | love | AI |
| 4 | AI | EOS |

Even if the model incorrectly predicts `like` at step 2, the next input is still `love`\.

![](../images/llm/Encoder_Decoder/teacher-forcing.jpg)

### Advantages

- Faster convergence.
- More stable training.
- Reduces error accumulation during training.

### Disadvantage: Exposure Bias

During training, the decoder receives correct previous tokens, but during inference, it receives its own predictions.

This difference can cause errors during actual generation.

---

# 8. Training vs Inference

It is important to understand that the decoder behaves differently during training and inference.

| Training | Inference |
|--------|--------|
| Target output is available | Target output is unavailable |
| Teacher forcing can be used | Uses previous predictions |
| Actual previous token may be provided | Predicted previous token is provided |
| Loss is calculated | Output is generated |
| Backpropagation updates weights | No weight updates |

### Training example

Target\:

`I love AI`

Decoder inputs\:

`SOS, I, love`

Expected outputs\:

`I, love, AI, EOS`

### Inference example

Decoder starts with\:

`SOS`

Prediction\:

`I`

Next input\:

`I`

Prediction\:

`love`

Next input\:

`love`

Prediction\:

`AI`

Next input\:

`AI`

Prediction\:

`EOS`

Generation stops.

---

# 9. Implementation using TensorFlow/Keras

Let's implement a basic Encoder–Decoder architecture using LSTM.

Our example is a simple sequence-to-sequence model that learns to map input sequences to output sequences.

For simplicity, we will use integer token IDs rather than a full natural-language dataset.

## Step 1: Import libraries

```python
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Embedding,
    Dense
)
```

## Step 2: Define model parameters

```python
vocab_size = 1000
embedding_dim = 128
latent_dim = 256

max_encoder_length = 20
max_decoder_length = 20
```

- `vocab_size`\: Number of unique tokens.
- `embedding_dim`\: Dimension of word embeddings.
- `latent_dim`\: Number of LSTM units.

## Step 3: Build the encoder

```python
encoder_inputs = Input(
    shape=(None,),
    name="encoder_inputs"
)

encoder_embedding = Embedding(
    vocab_size,
    embedding_dim,
    mask_zero=True
)(encoder_inputs)

encoder_lstm = LSTM(
    latent_dim,
    return_state=True
)

_, state_h, state_c = encoder_lstm(
    encoder_embedding
)

encoder_states = [state_h, state_c]
```

Explanation\:

- Input receives token IDs.
- Embedding converts tokens into dense vectors.
- LSTM processes the embedded sequence.
- `return_state=True` returns the final hidden and cell states.
- These states are passed to the decoder.

Notice that we do not need the complete sequence of encoder outputs in this basic architecture.

## Step 4: Build the decoder

```python
decoder_inputs = Input(
    shape=(None,),
    name="decoder_inputs"
)

decoder_embedding_layer = Embedding(
    vocab_size,
    embedding_dim,
    mask_zero=True
)

decoder_embedding = decoder_embedding_layer(
    decoder_inputs
)

decoder_lstm = LSTM(
    latent_dim,
    return_sequences=True,
    return_state=True
)

decoder_outputs, _, _ = decoder_lstm(
    decoder_embedding,
    initial_state=encoder_states
)
```

Explanation\:

- Decoder receives target tokens shifted by one position.
- Its embedding layer converts tokens into vectors.
- Initial hidden and cell states come from the encoder.
- `return_sequences=True` returns outputs for every decoder time step.

## Step 5: Output layer

```python
decoder_dense = Dense(
    vocab_size,
    activation="softmax"
)

decoder_outputs = decoder_dense(
    decoder_outputs
)
```

The Dense layer generates a probability distribution over the vocabulary at every time step.

## Step 6: Combine encoder and decoder

```python
model = Model(
    [encoder_inputs, decoder_inputs],
    decoder_outputs
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()
```

## Step 7: Train the model

Assume the following data has already been tokenized and padded\:

- `encoder_input_data`\: Input sequences.
- `decoder_input_data`\: Target sequences starting with SOS.
- `decoder_target_data`\: Target sequences shifted by one position.

```python
model.fit(
    [encoder_input_data, decoder_input_data],
    decoder_target_data,
    batch_size=32,
    epochs=50,
    validation_split=0.2
)
```

This trains the network using teacher forcing.

**Important\:** This is a model-building example. You still need to prepare the actual input-output pairs, use appropriate SOS/EOS tokens, and mask padded target positions when calculating the loss.

---

# 10. Inference Models

During inference, we cannot pass the complete target sequence because the target is unknown.

Therefore, we create separate encoder and decoder inference models.

### Encoder inference model

```python
encoder_model = Model(
    encoder_inputs,
    encoder_states
)
```

It receives an input sequence and returns the final hidden and cell states.

### Decoder inference model

```python
decoder_state_input_h = Input(
    shape=(latent_dim,)
)

decoder_state_input_c = Input(
    shape=(latent_dim,)
)

decoder_states_inputs = [
    decoder_state_input_h,
    decoder_state_input_c
]

decoder_single_input = Input(
    shape=(1,)
)

decoder_single_embedding = decoder_embedding_layer(
    decoder_single_input
)

decoder_outputs, state_h, state_c = decoder_lstm(
    decoder_single_embedding,
    initial_state=decoder_states_inputs
)

decoder_outputs = decoder_dense(decoder_outputs)

decoder_model = Model(
    [decoder_single_input] + decoder_states_inputs,
    [decoder_outputs, state_h, state_c]
)
```

### Sequence generation

```python
def decode_sequence(input_seq, sos_id, eos_id):

    # Encode input
    states = encoder_model.predict(
        input_seq,
        verbose=0
    )

    # Start token
    target_seq = np.array([[sos_id]])

    decoded_tokens = []

    while True:

        output_tokens, h, c = decoder_model.predict(
            [target_seq] + states,
            verbose=0
        )

        # Get highest probability token
        sampled_token = np.argmax(
            output_tokens[0, -1, :]
        )

        if sampled_token == eos_id:
            break

        decoded_tokens.append(sampled_token)

        # Update decoder input
        target_seq = np.array([[sampled_token]])

        # Update states
        states = [h, c]

        if len(decoded_tokens) >= max_decoder_length:
            break

    return decoded_tokens
```

This demonstrates the autoregressive generation process.

In a real application, you would also convert the returned token IDs back into words using your tokenizer.

---

# 11. Encoder–Decoder vs Transformer Architecture

Traditional Encoder–Decoder architectures commonly use RNN, LSTM, or GRU.

However, modern NLP has largely moved towards Transformer-based architectures.

Transformers replace recurrent processing with attention-based operations.
![](../images/llm/Encoder_Decoder/enc-dec-0.jpg)
![](../images/llm/Encoder_Decoder/transformer0.jpg)
![](../images/llm/Encoder_Decoder/encoder-decoder1.jpg)

### Traditional vs Transformer

| Feature | Traditional Seq2Seq | Transformer |
|--------|--------|--------|
| Main architecture | RNN/LSTM/GRU | Attention |
| Processing | Sequential | Highly parallelizable |
| Long dependencies | More difficult | Better handled |
| Context | Often fixed vector | Attention representations |
| Training | Sequential bottleneck | More parallel |
| Positional information | Naturally sequential | Positional encoding/embeddings |

### Transformer Encoder

The Transformer encoder consists of\:

1. Input embeddings.
2. Positional encoding.
3. Multi-head self-attention.
4. Feed-forward neural network.
5. Residual connections and layer normalization.

It processes the input sequence and generates contextual representations.

### Transformer Decoder

The Transformer decoder consists of\:

1. Output embeddings.
2. Positional encoding.
3. Masked multi-head self-attention.
4. Cross-attention with encoder output.
5. Feed-forward neural network.
6. Residual connections and layer normalization.

The decoder uses cross-attention to access information from the encoder.

**Important distinction\:** Not all modern LLMs use the complete Encoder–Decoder Transformer architecture. For example, GPT uses a decoder-only Transformer, while BERT uses an encoder-only Transformer.

---

# 12. Applications of Encoder–Decoder

**1\. Machine Translation**

Translates one language into another. Example: English → Nepali.

---

**2\. Text Summarization**

Converts long documents into shorter summaries.

---

**3\. Image Captioning**

Converts image features into descriptive text.

---

**4\. Speech Recognition**

Converts spoken audio into text.

---

**5\. Chatbots**

Generates responses based on user messages.

---

# 13. Advantages and Disadvantages

### Advantages

1. Handles variable-length input and output sequences.
2. Supports different input and output representations.
3. Learns complex relationships between input and output.
4. Can be applied to text, audio, and image-related tasks.
5. Can be combined with attention mechanisms.
6. Supports sequence generation.

### Disadvantages

1. Traditional RNN-based models have sequential computation limitations.
2. Basic architectures suffer from context vector bottleneck.
3. Long sequences are difficult to process.
4. Training can be computationally expensive.
5. Autoregressive inference can be slow.
6. Teacher forcing can introduce exposure bias.

---

# 14. Important Concepts to Remember

| Concept | Meaning |
|--------|--------|
| Encoder | Converts input into representations |
| Decoder | Generates output using encoded information |
| Context vector | Encoded information passed to decoder |
| Hidden state | Represents information learned at a time step |
| Cell state | LSTM's long-term memory |
| Seq2Seq | Sequence-to-sequence learning |
| Attention | Allows decoder to focus on relevant encoder states |
| Teacher forcing | Uses actual previous target token during training |
| Autoregressive | Generates output based on previous outputs |
| SOS | Start of Sequence |
| EOS | End of Sequence |
| Exposure bias | Difference between training and inference conditions |

## Final conceptual understanding

![](../images/llm/Encoder_Decoder/att-enc-dec-final.jpg)
The most important thing to understand is the relationship between the encoder, decoder, and attention\:

- **Encoder\:** Understands the input and converts it into numerical representations.
- **Decoder\:** Uses those representations to generate output one token at a time.
- **Context vector\:** Transfers information from encoder to decoder.
- **Attention\:** Allows the decoder to retrieve relevant information from different encoder time steps instead of depending only on one fixed vector.

