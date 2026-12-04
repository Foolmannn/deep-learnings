
# CNN vs ANN (Artificial Neural Network)

Both **Artificial Neural Networks (ANNs)** and **Convolutional Neural Networks (CNNs)** are deep learning models inspired by the human brain. However, they differ in their architecture, working principles, feature extraction methods, and applications.

The main difference is that **ANNs generally process data through fully connected layers, whereas CNNs use convolutional filters to automatically extract spatial features from data.**

## 1. Artificial Neural Network (ANN)

An Artificial Neural Network is a computational model inspired by biological neural networks. It consists of interconnected artificial neurons organized into different layers.

ANN typically consists of three types of layers\:

1. **Input Layer\:** Receives input features from the dataset.
2. **Hidden Layer(s)\:** Processes input using weights, biases, and activation functions.
3. **Output Layer\:** Produces the final prediction or classification.
![](../images/ann.jpg)
### Working of ANN

1. Input data is passed to the input layer.
2. Each neuron receives inputs and multiplies them by corresponding weights.
3. Bias is added to the weighted sum.
4. An activation function is applied.
5. The output is passed to the next layer.
6. The network calculates the prediction.
7. Backpropagation and an optimizer update weights to minimize the loss.

The mathematical representation of a neuron is\:

$$
y=f\left(\sum_{i=1}^{n}w_ix_i+b\right)
$$

Where\:

- $x_i$ \= Input values
- $w_i$ \= Weights
- $b$ \= Bias
- $f$ \= Activation function
- $y$ \= Output

### Characteristics of ANN

- Uses fully connected layers (in a standard feedforward ANN).
- Every neuron in one layer connects to every neuron in the next layer.
- Suitable for structured and numerical data.
- Does not inherently understand spatial relationships in images.
- Can require a large number of parameters for high-dimensional inputs.

### Applications of ANN

- House price prediction.
- Stock price prediction.
- Customer churn prediction.
- Credit risk assessment.
- Classification of structured datasets.

---

## 2. Convolutional Neural Network (CNN)

A Convolutional Neural Network is a specialized type of deep neural network mainly designed for processing grid-like data, particularly images.

Unlike traditional ANN, CNN uses convolutional filters (kernels) to automatically extract important features from input data.
![](../images/cnn/cnn_working_process.jpg)

### Main layers of CNN

**1\. Convolutional Layer**

- Applies filters (kernels) to the input image.
- Extracts features such as edges, textures, shapes, and patterns.
- Produces feature maps.

**2\. Activation Layer (ReLU)**

- Introduces non-linearity into the network.
- ReLU replaces negative values with zero.

$$
ReLU(x)=\max(0,x)
$$

**3\. Pooling Layer**

- Reduces the spatial dimensions of feature maps.
- Helps reduce computation.
- Common types include Max Pooling and Average Pooling.

**4\. Flattening Layer**

- Converts multidimensional feature maps into a one-dimensional vector.
- Passes the extracted features to fully connected layers.

**5\. Fully Connected Layer**

- Performs final classification based on extracted features.
- Similar to the traditional ANN architecture.

**6\. Output Layer**

- Produces the final prediction.
- Uses activation functions such as Softmax for multiclass classification.

### Characteristics of CNN

- Uses convolutional and pooling layers.
- Automatically extracts features from input data.
- Preserves spatial relationships between nearby pixels.
- Uses shared weights through convolutional filters.
- Generally requires fewer parameters than a fully connected network processing the same image.

### Applications of CNN

- Image classification.
- Face recognition.
- Object detection.
- Medical image analysis.
- Self-driving vehicles.
- Facial expression recognition.

---

## 3. Difference Between CNN and ANN

| Basis | ANN | CNN |
|--------|--------|--------|
| Full form | Artificial Neural Network | Convolutional Neural Network |
| Architecture | Mainly fully connected layers | Convolutional, pooling and fully connected layers |
| Data processing | General numerical and structured data | Mainly image and spatial data |
| Feature extraction | Often requires manual feature extraction | Automatically extracts features |
| Connectivity | Neurons are fully connected between adjacent layers | Uses local connections and shared filters |
| Parameters | Can have many parameters for image inputs | Usually fewer parameters for image inputs |
| Spatial information | Does not inherently preserve spatial relationships | Preserves spatial relationships |
| Weight sharing | Generally no | Yes, in convolutional layers |
| Computation | Can be expensive for high-dimensional image data | More efficient for many image-processing tasks |
| Applications | Prediction and classification | Image and video processing |

## 4. Architectural Comparison

**ANN**
![](../images/nn.jpg)

Input → Hidden Layers → Output

**CNN**
![](../images/cnn/cnn_architecture.jpg)

Input → Convolution → Pooling → Flatten → FC → Output

Consider an image of size $64 \times 64$ pixels with 3 color channels (RGB).

**In ANN\:**

First, the image is flattened into a one-dimensional vector\:

$$
64\times64\times3=12,288
$$

If the first hidden layer contains 1,000 neurons, the number of weights alone is\:

$$
12,288\times1,000=12,288,000
$$

**In CNN\:**

Instead of connecting every pixel to every neuron, CNN applies small filters (such as $3\times3$\) across the image.

The same filter weights are reused at different image locations, significantly reducing the number of parameters required for feature extraction.

This is one of the major advantages of CNN over traditional fully connected ANN for image processing.

---

## 5. Can CNN and ANN work together?

Yes. In fact, CNN architectures commonly use ANN-style fully connected layers.

For example, in image classification\:
![](../images/cnn/cnn_working_process.jpg)

1. CNN convolutional layers extract image features.
2. Pooling layers reduce feature dimensions.
3. Flattening converts feature maps into a vector.
4. Fully connected ANN layers process extracted features.
5. Output layer predicts the image class.

Therefore, CNN is not completely separate from ANN. **CNN is a specialized type of neural network that often incorporates fully connected ANN layers.**

---

## 6. Summary

| ANN | CNN |
|--------|--------|
| General-purpose neural network | Specialized neural network |
| Best suited for structured data | Best suited for image and spatial data |
| Learns relationships between input features | Learns spatial patterns and hierarchical features |
| Usually requires more manual feature engineering | Automatically extracts relevant features |

**Conclusion\:** ANN is useful for general-purpose prediction and classification tasks, especially with structured data. CNN is more suitable for image-related tasks because it automatically learns spatial features using convolution and pooling operations.

---


