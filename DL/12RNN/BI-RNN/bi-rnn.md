# **Bidirectional RNN (BiRNN)**

## **1. What is a Bidirectional RNN?**

A **Bidirectional Recurrent Neural Network (BiRNN)** is an extension of a traditional RNN that processes sequential data in two directions:

1. **Forward RNN:** Processes the sequence from past to future.
2. **Backward RNN:** Processes the sequence from future to past.

The outputs from both directions are combined to produce a richer representation of the sequence.

![](../../images/rnn/bi_RNN1.jpg)

## **2. How does it work?**

Consider the sentence:

"The movie was surprisingly good."

- Forward RNN reads: The → movie → was → surprisingly → good.
- Backward RNN reads: good → surprisingly → was → movie → The.

At each time step, information from both directions is combined.

This allows the network to understand a word using both previous and upcoming context.

## **3. Mathematical Representation**

**Forward hidden state:**

\\[ \overrightarrow{h_t} = f(W_f x_t+U_f\overrightarrow{h\_{t-1}}+b_f) \\]

**Backward hidden state:**

\\[ \overleftarrow{h_t} = f(W_b x_t+U_b\overleftarrow{h\_{t+1}}+b_b) \\]

**Combined output:**

Usually, both hidden states are concatenated:

\\[ h_t=[\overrightarrow{h_t};\overleftarrow{h_t}] \\]

The combined representation is passed to the next layer or output layer.

## **4. Bidirectional RNN Architecture Types**

Bidirectional processing can be applied to different recurrent units:

- **BiRNN:** Bidirectional Vanilla RNN.
- **BiLSTM:** Bidirectional LSTM.
- **BiGRU:** Bidirectional GRU.

BiLSTM and BiGRU are particularly useful because they combine bidirectional context with gating mechanisms.

## **5. Keras Implementation**

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    Bidirectional,
    LSTM,
    Dense
)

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

model.summary()
```

Here:

- First BiLSTM processes the complete sequence in both directions.
- Second BiLSTM learns deeper contextual representations.
- Dense layer generates the final prediction.

By default, Keras concatenates forward and backward outputs. Therefore, a BiLSTM with 64 units per direction produces 128 output features per time step.

## **6. Advantages and Disadvantages**

| Advantages                          | Disadvantages                                       |
| ----------------------------------- | --------------------------------------------------- |
| Understands past and future context | Higher computational cost                           |
| Better contextual representation    | More parameters                                     |
| Useful for NLP tasks                | Requires complete sequence availability             |
| Improves sequence understanding     | Unsuitable for strictly causal real-time prediction |

## **7. Applications**

- Sentiment analysis
- Named Entity Recognition (NER)
- Part-of-Speech (POS) tagging
- Speech recognition
- Machine translation
- Text classification

## **8. Unidirectional vs Bidirectional RNN**

| Feature               | Unidirectional   | Bidirectional               |
| --------------------- | ---------------- | --------------------------- |
| Processing            | One direction    | Both directions             |
| Context               | Past information | Past and future information |
| Computation           | Lower            | Higher                      |
| Real-time prediction  | Suitable         | Generally unsuitable        |
| Context understanding | Limited          | Richer                      |

**Key points for revision**

- BiRNN processes sequences in forward and backward directions.
- Combines both hidden representations, commonly using concatenation.
- Captures past and future contextual information.
- BiLSTM and BiGRU are common practical variants.
- Requires access to the complete sequence, making it unsuitable for strictly real-time causal prediction.

**Remember:** A normal RNN asks, "What information have I seen so far?" A Bidirectional RNN additionally asks, "What information comes after this position?"