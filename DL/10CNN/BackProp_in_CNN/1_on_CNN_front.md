
# Backpropagation in CNN: Flatten Layer, Max Pooling Layer, and Convolution Layer

Backpropagation in a Convolutional Neural Network (CNN) is the process of propagating the error from the output layer towards the input layer to calculate gradients and update the network's learnable parameters.

During forward propagation, data flows as\:

$$
\text{Input} \rightarrow \text{Convolution}
\rightarrow \text{ReLU} \rightarrow \text{Max Pooling}
\rightarrow \text{Flatten} \rightarrow \text{Fully Connected}
$$

During backpropagation, the direction is reversed\:

$$
\text{Output} \rightarrow \text{Fully Connected}
\rightarrow \boxed{\text{Flatten}}
\rightarrow \boxed{\text{Max Pooling}}
\rightarrow \boxed{\text{Convolution}}
$$

Let's understand the backpropagation of each layer individually, including formulas and numerical examples.

---

# 1. Backpropagation in Flatten Layer

## 1.1 What is a Flatten Layer?

A Flatten layer converts multidimensional feature maps (2D or 3D) into a one-dimensional vector.

It is generally used between convolutional layers and fully connected (dense) layers.

**Example\:**

Suppose the output of a pooling layer is a feature map of size $2 \times 2$\.

**Before Flattening**

# 1

# 2

# 3

# 4

**Flatten**

**After Flattening**

A 2 × 2 feature map becomes a 1D vector $$1, 2, 3, 4$$.

Mathematically\:

$$
X =
\begin{bmatrix}
1 & 2\\
3 & 4
\end{bmatrix}
$$

After flattening\:

$$
X_{\text{flat}} = [1,2,3,4]
$$

## 1.2 How does Backpropagation work in Flatten?

During backpropagation, the gradient received from the fully connected layer is passed backward through the Flatten layer.

The important point is\:

**Flatten does not have any learnable parameters. It only changes the shape of the data.**

Therefore, it does not calculate weight or bias gradients.

It simply reshapes the incoming gradient back into the original dimensions.

Suppose the gradient received from the fully connected layer is\:

$$
\frac{\partial L}{\partial X_{\text{flat}}}
=
[0.1,0.2,0.3,0.4]
$$

The Flatten layer reshapes it into\:

$$
\frac{\partial L}{\partial X}
=
\begin{bmatrix}
0.1 & 0.2\\
0.3 & 0.4
\end{bmatrix}
$$

Thus, the gradient is passed to the previous pooling layer.

## 1.3 Mathematical Formula

If the flattening operation is represented by\:

$$
Y = \operatorname{Flatten}(X)
$$

Then\:

$$
\boxed{
\frac{\partial L}{\partial X}
=
\operatorname{Reshape}
\left(
\frac{\partial L}{\partial Y}
\right)
}
$$

Here\:

- $X$ \= Input feature map.
- $Y$ \= Flattened output.
- $L$ \= Loss function.
- $\frac{\partial L}{\partial Y}$ \= Incoming gradient.
- $\frac{\partial L}{\partial X}$ \= Gradient passed to the previous layer.

**Important points\:**

1. Flatten has no trainable weights or biases.
2. It does not perform any mathematical transformation on the values.
3. It only changes the shape of the feature maps.
4. During backpropagation, it reshapes the gradient into its original dimensions.
5. The reshaped gradient is passed to the previous pooling layer.

---

# 2. Backpropagation in Max Pooling Layer

## 2.1 What is Max Pooling?

Max Pooling is a downsampling operation used in CNNs to reduce the spatial dimensions of feature maps.

It selects the maximum value from a particular region (window).

For example, consider a $4 \times 4$ feature map and a $2 \times 2$ pooling window with stride 2.

**Input feature map\:**

$$
X =
\begin{bmatrix}
1 & 3 & 2 & 4\\
5 & 6 & 1 & 2\\
7 & 2 & 8 & 3\\
4 & 1 & 9 & 5
\end{bmatrix}
$$

Divide the matrix into four $2 \times 2$ regions.

**Max Pooling: Forward Pass**

Region 1

Maximum = 6

Region 2

Maximum = 4

Region 3

Maximum = 7

Region 4

Maximum = 9

---

**Output Feature Map**

Output dimensions: 2 × 2

The output is\:

$$
Y =
\begin{bmatrix}
6 & 4\\
7 & 9
\end{bmatrix}
$$

## 2.2 How does Backpropagation work in Max Pooling?

During backpropagation, the gradient is passed only to the position that produced the maximum value during forward propagation.

All other positions receive zero gradient.

This is because Max Pooling selects only the maximum value from each pooling region.

**Example\:**

Suppose the gradient received from the next layer is\:

$$
\frac{\partial L}{\partial Y}
=
\begin{bmatrix}
0.1 & 0.2\\
0.3 & 0.4
\end{bmatrix}
$$

We distribute these gradients back to their original maximum positions.

### Step-by-step gradient distribution

**Region 1\:**

$$
\begin{bmatrix}
1 & 3\\
5 & 6
\end{bmatrix}
$$

Maximum value = 6.

Its corresponding gradient is 0.1.

$$
\begin{bmatrix}
0 & 0\\
0 & 0.1
\end{bmatrix}
$$

**Region 2\:**

$$
\begin{bmatrix}
2 & 4\\
1 & 2
\end{bmatrix}
$$

Maximum value = 4.

Its corresponding gradient is 0.2.

$$
\begin{bmatrix}
0 & 0.2\\
0 & 0
\end{bmatrix}
$$

**Region 3\:**

$$
\begin{bmatrix}
7 & 2\\
4 & 1
\end{bmatrix}
$$

Maximum value = 7.

Its corresponding gradient is 0.3.

$$
\begin{bmatrix}
0.3 & 0\\
0 & 0
\end{bmatrix}
$$

**Region 4\:**

$$
\begin{bmatrix}
8 & 3\\
9 & 5
\end{bmatrix}
$$

Maximum value = 9.

Its corresponding gradient is 0.4.

$$
\begin{bmatrix}
0 & 0\\
0.4 & 0
\end{bmatrix}
$$

## 2.3 Final Gradient Matrix

Combining all four regions\:

$$
\boxed{
\frac{\partial L}{\partial X}
=
\begin{bmatrix}
0 & 0 & 0 & 0.2\\
0 & 0.1 & 0 & 0\\
0.3 & 0 & 0 & 0\\
0 & 0 & 0.4 & 0
\end{bmatrix}
}
$$

Notice that only the maximum-value positions receive gradients.

## 2.4 Mathematical Formula

For a pooling region $R$\:

$$
Y = \max_{i \in R} X_i
$$

During backpropagation\:

$$
\boxed{
\frac{\partial L}{\partial X_i}
=
\begin{cases}
\frac{\partial L}{\partial Y}, & X_i = Y\\
0, & X_i \neq Y
\end{cases}
}
$$

This means\:

- Maximum element receives the incoming gradient.
- All non-maximum elements receive zero gradient.
- The maximum position is remembered during forward propagation using an argmax index or mask.

**Important points\:**

1. Max Pooling has no learnable weights or biases.
2. It reduces the spatial dimensions of feature maps.
3. During backpropagation, gradients are sent only to maximum-value positions.
4. Other positions receive zero gradients.
5. The maximum positions must be remembered from forward propagation.

*Note\:* If multiple elements share the same maximum value, the implementation may select one position or distribute the gradient according to its tie-handling rule.

---

# 3. Backpropagation in Convolution Layer

This is one of the most important parts of CNN backpropagation because the convolution layer contains learnable parameters.

These parameters include\:

- Filters (kernels).
- Weights.
- Biases.

During backpropagation, these parameters are updated to minimize the loss function.

## 3.1 Understanding Convolution (Forward Pass)

A convolution layer applies filters (kernels) to an input image or feature map to extract important features.

For example, consider an input feature map\:

$$
X =
\begin{bmatrix}
1 & 2 & 3\\
4 & 5 & 6\\
7 & 8 & 9
\end{bmatrix}
$$

And a $2 \times 2$ filter\:

$$
K =
\begin{bmatrix}
1 & 0\\
0 & -1
\end{bmatrix}
$$

Assume stride = 1 and padding = 0.

The convolution operation is performed by multiplying corresponding elements and adding their results.

**First position\:**

$$
(1\times1)+(2\times0)+(4\times0)+(5\times-1)
$$

$$
=1-5=-4
$$

**Second position\:**

$$
(2\times1)+(3\times0)+(5\times0)+(6\times-1)
$$

$$
=2-6=-4
$$

Similarly, the remaining positions are calculated.

The output feature map becomes\:

$$
Y =
\begin{bmatrix}
-4 & -4\\
-4 & -4
\end{bmatrix}
$$

## 3.2 How does Backpropagation work in Convolution?

During backpropagation, the convolution layer receives gradients from the previous Max Pooling layer (or another layer).

It calculates three important things\:

1. Gradient with respect to the filter weights.
2. Gradient with respect to the bias.
3. Gradient with respect to the input feature map.

Let's understand each one.

### A. Gradient with respect to Filter Weights

The filter weights are updated based on how much they contributed to the error.

The gradient of the loss with respect to a filter weight is calculated by multiplying the corresponding input values by the gradients received from the output feature map and summing them.

Consider\:

Input\:

$$
X =
\begin{bmatrix}
1 & 2 & 3\\
4 & 5 & 6\\
7 & 8 & 9
\end{bmatrix}
$$

Output gradient\:

$$
\frac{\partial L}{\partial Y}
=
\begin{bmatrix}
1 & 2\\
3 & 4
\end{bmatrix}
$$

For the filter\:

$$
K =
\begin{bmatrix}
k_{11} & k_{12}\\
k_{21} & k_{22}
\end{bmatrix}
$$

The gradient for each filter weight is calculated as follows.

**Gradient of $k_{11}$\:**

$$
\frac{\partial L}{\partial k_{11}}
=
(1\times1)+(2\times2)+(4\times3)+(5\times4)
$$

$$
=1+4+12+20
$$

$$
\boxed{=37}
$$

**Gradient of $k_{12}$\:**

$$
\frac{\partial L}{\partial k_{12}}
=
(2\times1)+(3\times2)+(5\times3)+(6\times4)
$$

$$
=2+6+15+24
$$

$$
\boxed{=47}
$$

**Gradient of $k_{21}$\:**

$$
\frac{\partial L}{\partial k_{21}}
=
(4\times1)+(5\times2)+(7\times3)+(8\times4)
$$

$$
=4+10+21+32
$$

$$
\boxed{=67}
$$

**Gradient of $k_{22}$\:**

$$
\frac{\partial L}{\partial k_{22}}
=
(5\times1)+(6\times2)+(8\times3)+(9\times4)
$$

$$
=5+12+24+36
$$

$$
\boxed{=77}
$$

Therefore, the filter gradient becomes\:

$$
\boxed{
\frac{\partial L}{\partial K}
=
\begin{bmatrix}
37 & 47\\
67 & 77
\end{bmatrix}
}
$$

This gradient tells us how much each filter weight contributes to the loss.

### B. Gradient with respect to Bias

A bias is an additional learnable parameter added to the output of the convolution operation.

The bias gradient is calculated by summing all the gradients received from the output feature map.

Mathematically\:

$$
\boxed{
\frac{\partial L}{\partial b}
=
\sum_{i,j}
\frac{\partial L}{\partial Y_{ij}}
}
$$

Using our example\:

$$
\frac{\partial L}{\partial b}
=1+2+3+4
$$

$$
\boxed{\frac{\partial L}{\partial b}=10}
$$

Therefore, the bias gradient is 10.

### C. Gradient with respect to Input Feature Map

This is another important operation.

The gradient with respect to the input feature map is calculated by propagating the output gradients backward through the filter.

In simple terms\:

- The output gradient is multiplied by the corresponding filter weights.
- The resulting values are placed in their corresponding input positions.
- Overlapping contributions are added together.

Using our example\:

Filter\:

$$
K =
\begin{bmatrix}
1 & 0\\
0 & -1
\end{bmatrix}
$$

Output gradient\:

$$
G =
\begin{bmatrix}
1 & 2\\
3 & 4
\end{bmatrix}
$$

We distribute the gradients through the filter.

**Gradient distribution**

Each output-gradient value contributes to a 2 × 2 input region.

**Gradient 1**

# 1

Top-left position

**Gradient 2**

# 2

Top-right position

**Gradient 3**

# 3

Bottom-left position

**Gradient 4**

# 4

Bottom-right position

Each gradient is distributed according to the filter weights. Overlapping positions are summed.

The final input gradient is\:

$$
\boxed{
\frac{\partial L}{\partial X}
=
\begin{bmatrix}
1 & 2 & 0\\
3 & 3 & -2\\
0 & -3 & -4
\end{bmatrix}
}
$$

For example, the middle element receives contributions from four overlapping convolution windows\:

$$
5?
$$

More precisely, at the center input position\:

$$
(1\times -1)+(2\times 0)+(3\times0)+(4\times1)
$$

$$
=-1+4=3
$$

Therefore, the center gradient is 3.

## 3.3 Updating Filter Weights and Bias

After calculating the gradients, the filter weights and biases are updated using an optimization algorithm such as Gradient Descent or Adam.

The basic gradient descent update rule is\:

$$
\boxed{
K_{\text{new}}
=
K_{\text{old}}-
\eta\frac{\partial L}{\partial K}
}
$$

Similarly, for bias\:

$$
\boxed{
b_{\text{new}}
=
b_{\text{old}}-
\eta\frac{\partial L}{\partial b}
}
$$

Where\:

- $K_{\text{old}}$ \= Original filter weights.
- $K_{\text{new}}$ \= Updated filter weights.
- $\eta$ \= Learning rate.
- $\frac{\partial L}{\partial K}$ \= Filter weight gradient.
- $b$ \= Bias.

For example, if the learning rate is 0.01\:

Original filter\:

$$
K =
\begin{bmatrix}
1 & 0\\
0 & -1
\end{bmatrix}
$$

Gradient\:

$$
\frac{\partial L}{\partial K}
=
\begin{bmatrix}
37 & 47\\
67 & 77
\end{bmatrix}
$$

Updated filter\:

$$
K_{\text{new}}
=
\begin{bmatrix}
1 & 0\\
0 & -1
\end{bmatrix}
-
0.01
\begin{bmatrix}
37 & 47\\
67 & 77
\end{bmatrix}
$$

$$
\boxed{
K_{\text{new}}
=
\begin{bmatrix}
0.63 & -0.47\\
-0.67 & -1.77
\end{bmatrix}
}
$$

The filter weights are adjusted to reduce the loss.

**Important points\:**

1. Convolution layers contain learnable filters and biases.
2. Backpropagation calculates gradients for filter weights.
3. Bias gradients are calculated by summing the output gradients.
4. Input gradients are calculated by distributing gradients through the filter.
5. Filters and biases are updated using an optimizer.
6. Multiple filters learn to detect different features such as edges, shapes, textures, and patterns.

---

# 4. Complete Backpropagation Flow in CNN

Now let's connect all three layers to understand how gradients flow backward through a CNN.

**Fully Connected Layer**

Calculates gradients from the loss

**Flatten Layer**

(Reshapes gradients)

Converts 1D gradients back to multidimensional form

**Max Pooling Layer**

(Routes gradients)

Passes gradients only to maximum-value positions

**Convolution Layer**

(Calculates gradients)

Computes filter, bias and input gradients

**Previous Layer / Input**

Continues gradient propagation backward

Conceptual backward flow (other layers such as ReLU also participate).

## 5. Comparison of Backpropagation in These Three Layers

| Feature | Flatten | Max Pooling | Convolution |
|--------|--------|--------|--------|
| Main operation | Reshaping | Maximum selection | Feature extraction |
| Learnable parameters | No | No | Yes |
| Weight gradient | No | No | Yes |
| Bias gradient | No | No | Yes |
| Input gradient | Reshaped | Routed to maximum positions | Calculated using filters |
| Main purpose | Pass gradients | Distribute gradients | Update filters |

## 6. Important Formulas for Exams

These are the important formulas to remember.

**1\. Flatten Layer**

$$
\frac{\partial L}{\partial X}
=
\operatorname{Reshape}
\left(
\frac{\partial L}{\partial Y}
\right)
$$

**2\. Max Pooling Layer**

$$
\frac{\partial L}{\partial X_i}
=
\begin{cases}
\frac{\partial L}{\partial Y}, & X_i=\max(X)\\
0, & \text{Otherwise}
\end{cases}
$$

**3\. Convolution Layer – Filter Gradient**

$$
\frac{\partial L}{\partial K}
=
X * \frac{\partial L}{\partial Y}
$$

Here, the expression represents the sum of input patches multiplied by their corresponding output gradients (cross-correlation convention).

**4\. Convolution Layer – Bias Gradient**

$$
\frac{\partial L}{\partial b}
=
\sum_{i,j}\frac{\partial L}{\partial Y_{ij}}
$$

**5\. Convolution Layer – Input Gradient**

$$
\frac{\partial L}{\partial X}
=
\text{Gradient propagated through the filter}
$$

**6\. Weight Update Rule**

$$
W_{\text{new}}
=
W_{\text{old}}-
\eta\frac{\partial L}{\partial W}
$$

---

**Final concept to remember\:** Flatten reshapes the gradient, Max Pooling routes the gradient to maximum positions, and Convolution calculates gradients for filters, biases, and input feature maps. Together, these operations allow CNNs to learn useful image features by minimizing the loss function.

---
