# Pretrained Models in CNN (Convolutional Neural Networks) – Detailed Notes

https://keras.io/api/applications/

## 1. Introduction to Pretrained Models

A **pretrained model** is a deep learning model that has already been trained on a large dataset and has learned useful patterns, features, and representations from that data.

Instead of training a CNN from scratch, we can take an already-trained CNN and use its learned knowledge for a new task.

For example\:

- A CNN trained on ImageNet can recognize thousands of objects.
- We can reuse that model to classify images of cats and dogs.
- We can further train it to recognize specific objects, such as different types of flowers, vehicles, or medical images.

This approach is called **Transfer Learning**\.
![](../../images/cnn/pre_trained/transfer_learning.jpg)

### Why do we use pretrained models?

Training a CNN from scratch requires\:

1. A large amount of labeled training data.
2. High computational resources (GPU/TPU).
3. Significant training time.
4. Careful hyperparameter tuning.
5. A large amount of experimentation.

Pretrained models reduce these requirements because they already contain learned features.

---

## 2. How Does a Pretrained CNN Work?

A CNN learns different levels of features as information passes through its layers.

Consider a CNN trained on ImageNet.
![](../../images/cnn/pre_trained/features_learning.jpg)

The CNN generally learns the following features\:

| CNN layers | Features learned |
|--------|--------|
| Initial convolution layers | Edges, lines, corners |
| Middle convolution layers | Textures, patterns, shapes |
| Deep convolution layers | Object parts, complex structures |
| Fully connected layers | High-level semantic information and class-specific representations |

**Example: Cat classification**

When a CNN processes a cat image\:

- Early layers detect edges and curves.
- Middle layers detect fur textures, eyes, and ears.
- Deeper layers combine these features to recognize the cat.
- The classification layer predicts the final class.

The important point is that many of these learned features are useful for other image classification tasks as well.

Therefore, we can reuse the learned convolutional layers instead of learning everything again.

---

## 3. Transfer Learning

**Transfer Learning** is a machine learning technique in which knowledge learned from one task or dataset is transferred to another related task.

In CNNs, we usually take a model trained on a large dataset and adapt it to a smaller, task-specific dataset.

### Example

Suppose we have\:

- Source task: Classifying 1,000 different categories of images using ImageNet.
- Target task: Classifying images into two categories: cats and dogs.

Instead of training a new CNN from scratch, we reuse the pretrained CNN and modify its classification layer.

![](../../images/cnn/pre_trained/pretraining_vs_transfer.jpg)

### Steps involved in Transfer Learning

1. Select a pretrained CNN model.
2. Load its pretrained weights.
3. Remove or replace the original classification layer.
4. Add a new classification layer suitable for the target task.
5. Freeze some or all pretrained layers.
6. Train the newly added layers using the target dataset.
7. Optionally unfreeze some pretrained layers and fine-tune them.

### Advantages of Transfer Learning

- Requires less training data.
- Reduces training time.
- Requires fewer computational resources.
- Often provides better accuracy on small datasets.
- Reduces the risk of overfitting when used appropriately.
- Makes it easier to build complex CNN applications.

---

## 4. Main Approaches to Using Pretrained Models

There are two major approaches to using pretrained CNN models.

### A. Feature Extraction

Feature extraction is an approach in which we use the pretrained CNN as a fixed feature extractor.

In this approach\:

- Load the pretrained model.
- Remove its original classification layer.
- Freeze all pretrained convolutional layers.
- Add a new classifier.
- Train only the newly added classifier.
![](../../images/cnn/pre_trained/pretrained_model.jpg)

**How does it work?**

Suppose a pretrained CNN has learned to recognize edges, textures, shapes, and object parts.

We pass our new images through the pretrained CNN. It extracts meaningful features from the images.

These features are then passed to a newly added classifier that learns to distinguish our target classes.

**Example\:**

Using a pretrained ResNet50 model to classify\:

- Apples
- Bananas
- Oranges

The convolutional layers remain frozen, and only the new classification layer is trained.

**Advantages\:**

- Faster training.
- Requires fewer computational resources.
- Works well with small datasets.
- Less chance of destroying previously learned features.

**Disadvantages\:**

- The pretrained feature extractor cannot adapt to the new dataset.
- May provide lower accuracy when the target dataset is significantly different from the original dataset.

### B. Fine-Tuning

Fine-tuning is a transfer learning technique in which we unfreeze some or all pretrained layers and train them further using the new dataset.

Unlike feature extraction, the pretrained weights are updated during training.
![](../../images/cnn/pre_trained/fine_tuned.jpg)

**How does it work?**

1. Load the pretrained CNN.
2. Replace the original classification layer.
3. Initially freeze the pretrained layers.
4. Train the new classification head.
5. Unfreeze some deeper convolutional layers.
6. Continue training with a small learning rate.

**Example\:**

Suppose we use ResNet50 pretrained on ImageNet to classify different types of plant diseases.

The pretrained model already understands general image features, but it may not understand disease-specific leaf patterns.

By fine-tuning deeper layers, the model learns features that are more relevant to plant disease classification.

**Advantages\:**

- Allows the model to adapt to the new dataset.
- Can improve classification accuracy.
- Useful when the target dataset is different from the original dataset.

**Disadvantages\:**

- Requires more computational resources.
- Takes longer than feature extraction.
- Can cause overfitting with small datasets.
- Large learning rates can destroy pretrained knowledge (catastrophic forgetting).

### Feature Extraction vs Fine-Tuning

| Feature Extraction | Fine-Tuning |
|--------|--------|
| Pretrained layers are frozen. | Some or all pretrained layers are unfrozen. |
| Weights are not updated. | Weights are updated. |
| Only new classifier is trained. | Pretrained layers and classifier are trained. |
| Faster training. | Comparatively slower. |
| Requires fewer resources. | Requires more resources. |
| Useful for small datasets. | Useful when sufficient target data is available. |

---

# 5. Popular Pretrained CNN Models

Several CNN architectures have been pretrained on large datasets such as ImageNet.

The most popular pretrained CNN models are\:

**1\. LeNet-5**

- Developed by Yann LeCun and colleagues.
- One of the earliest successful CNN architectures.
- Designed primarily for handwritten digit recognition.
- Contains convolution, pooling, and fully connected layers.
- Commonly associated with the MNIST dataset.

---

**2\. AlexNet (2012)**

- Developed by Alex Krizhevsky and colleagues.
- Won the ImageNet Large Scale Visual Recognition Challenge (ILSVRC) in 2012.
- Uses ReLU activation.
- Uses Dropout to reduce overfitting.
- Uses max pooling and multiple convolutional layers.
- Played a major role in popularizing deep learning for computer vision.

---

**3\. VGG16 and VGG19 (2014)**

- Developed by the Visual Geometry Group at Oxford.
- VGG16 contains 16 weight layers.
- VGG19 contains 19 weight layers.
- Uses small 3 × 3 convolution filters.
- Has a simple and uniform architecture.
- Has a large number of parameters, making it computationally expensive.

---

**4\. GoogLeNet (Inception v1) (2014)**

- Developed by Google researchers.
- Won ILSVRC 2014.
- Introduced the Inception module.
- Uses multiple filter sizes in parallel.
- Uses 1 × 1 convolutions to reduce dimensionality.
- Achieves good performance with relatively fewer parameters than VGG16.

---

**5\. ResNet (2015)**

- Developed by Microsoft Research.
- Introduced residual connections (skip connections).
- Helps solve the degradation problem in very deep networks.
- Allows gradients to flow more effectively through deep networks.
- Popular versions include ResNet18, ResNet34, ResNet50, ResNet101, and ResNet152.

---

**6\. MobileNet**

- Developed by Google.
- Designed for mobile and embedded devices.
- Uses depthwise separable convolutions.
- Reduces computational cost and model size.
- Suitable for mobile applications and real-time image classification.

---

**7\. DenseNet**

- Introduced dense connections between layers.
- Each layer receives feature maps from previous layers.
- Encourages feature reuse.
- Improves information and gradient flow.
- Can reduce the number of parameters compared with some traditional deep architectures.

---

**8\. EfficientNet**

- Developed by Google researchers.
- Uses compound scaling.
- Scales network depth, width, and input resolution together.
- Provides a strong balance between accuracy and computational efficiency.
- Suitable for image classification and other computer vision tasks.

---

## 6. Important Concepts Behind Popular CNN Architectures

To understand why these models are effective, we should understand some of their important architectural innovations.

### A. Inception Module (GoogLeNet)

The Inception module performs multiple convolution operations in parallel.

For example, it can apply\:

- 1 × 1 convolution.
- 3 × 3 convolution.
- 5 × 5 convolution.
- 3 × 3 max pooling.

The resulting feature maps are concatenated along the channel dimension.
![](../../images/cnn/pre_trained/googlenet.jpg)

**Main purpose\:**

- Capture features at different scales.
- Improve feature representation.
- Reduce computational cost using 1 × 1 convolutions.

### B. Residual Connections (ResNet)

As CNNs become deeper, training becomes difficult because of vanishing gradients and the degradation problem.

ResNet introduces shortcut connections that allow information to skip one or more layers.

The residual learning equation is\:

$$
y=F(x)+x
$$

Where\:

- $x$ \= Input to the residual block.
- $F(x)$ \= Output of the stacked convolutional layers.
- $y$ \= Final output.
![](../../images/cnn/pre_trained/resnet.jpg)

**Main purpose\:**

- Improve gradient flow.
- Make deeper CNNs easier to train.
- Learn residual mappings instead of directly learning the entire transformation.

### C. Depthwise Separable Convolution (MobileNet)

Traditional convolution performs spatial filtering and channel mixing together.

MobileNet separates these operations into two steps\:

1. **Depthwise convolution\:** Applies a separate spatial filter to each input channel.
2. **Pointwise convolution\:** Uses 1 × 1 convolution to combine information across channels.
![](../../images/cnn/pre_trained/mobilenet.jpg)

**Main purpose\:**

- Reduce the number of parameters.
- Reduce computation.
- Make CNNs efficient for mobile devices.

### D. Dense Connections (DenseNet)

In DenseNet, each layer receives the feature maps from all preceding layers.

The mathematical representation is\:

$$
x_l=H_l([x_0,x_1,\ldots,x_{l-1}])
$$

Where\:

- $x_l$ \= Output of the current layer.
- $H_l$ \= Transformation performed by the layer.
- $[\,]$ \= Concatenation of previous feature maps.

**Main purpose\:**

- Encourage feature reuse.
- Improve information flow.
- Help gradients propagate through the network.

---

# 7. Practical Implementation Using TensorFlow/Keras

Let's implement transfer learning using the pretrained MobileNetV2 model.

### Step 1: Import libraries

```python
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
```

### Step 2: Load the pretrained model

```python
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)
```

Explanation\:

- `weights="imagenet"`\: Loads weights learned from ImageNet.
- `include_top=False`\: Removes the original classification head.
- `input_shape`\: Defines the input image dimensions.

### Step 3: Freeze the pretrained layers

```python
base_model.trainable = False
```

This prevents pretrained weights from being updated during training.

### Step 4: Add a new classification head

```python
model = models.Sequential([
    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation="relu"),

    layers.Dropout(0.5),

    layers.Dense(2, activation="softmax")
])
```

Explanation\:

| Layer | Purpose |
|--------|--------|
| MobileNetV2 | Extracts pretrained features |
| GlobalAveragePooling2D | Converts feature maps into a feature vector |
| Dense(128) | Learns task-specific representations |
| Dropout(0.5) | Reduces overfitting |
| Dense(2) | Predicts two classes |

### Step 5: Compile the model

```python
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
```

### Step 6: Train the model

Assuming `train_ds` and `validation_ds` are prepared TensorFlow datasets\:

```python
history = model.fit(
    train_ds,
    validation_data=validation_ds,
    epochs=10
)
```

At this point, we have performed feature extraction.

---

## 8. Fine-Tuning Using Keras

After training the classification head, we can unfreeze some deeper layers of MobileNetV2.

```python
base_model.trainable = True

# Freeze the earlier layers
for layer in base_model.layers[:-30]:
    layer.trainable = False
```

Here, we allow the last 30 layers to be trainable.

Now compile the model again using a smaller learning rate.

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
```

Continue training\:

```python
history_fine = model.fit(
    train_ds,
    validation_data=validation_ds,
    epochs=5
)
```

**Important\:** Always recompile the model after changing layer trainability so that the updated trainable weights are reflected in the training process.

---

# 9. Applications of Pretrained CNN Models

Pretrained CNN models are widely used in real-world applications.

**Medical image analysis**

Detecting diseases from X-rays, CT scans, and MRI images.

**Autonomous vehicles**

Recognizing vehicles, pedestrians, traffic signs, and roads.

**Agriculture**

Identifying plant diseases and classifying crops.

**Face recognition**

Face detection and facial feature extraction.

**Industrial inspection**

Detecting defects in manufactured products.

**Remote sensing**

Land-use classification and satellite image analysis.

---

# 10. Advantages and Disadvantages of Pretrained CNN Models

### Advantages

1. **Reduced training time\:** The model already has learned features, reducing the amount of training required.
2. **Less training data\:** Can work effectively with relatively small datasets.
3. **Better performance\:** Often provides better results than training from scratch on limited data.
4. **Computational efficiency\:** Reduces the computational resources required for training.
5. **Reusability\:** The same pretrained model can be adapted to multiple related tasks.

### Disadvantages

1. **Domain mismatch\:** Features learned from ImageNet may not be optimal for medical or satellite images.
2. **Large model size\:** Some pretrained CNNs require substantial memory and storage.
3. **Overfitting\:** Fine-tuning on a very small dataset can cause overfitting.
4. **Computational requirements\:** Deep models may still require GPUs for efficient fine-tuning.
5. **Pretrained bias\:** Models may inherit biases and limitations from their original training datasets.

---

# 11. Comparison of Popular Pretrained CNN Models

| Model | Main innovation | Key characteristic |
|--------|--------|--------|
| AlexNet | ReLU, Dropout | Popularized deep CNNs |
| VGG16 | Small 3 × 3 filters | Simple and deep architecture |
| GoogLeNet | Inception module | Parallel multi-scale processing |
| ResNet | Residual connections | Supports very deep networks |
| MobileNet | Depthwise separable convolution | Lightweight architecture |
| DenseNet | Dense connections | Feature reuse |
| EfficientNet | Compound scaling | Accuracy and efficiency balance |

---

# 12. Important Terms to Remember

| Term | Meaning |
|--------|--------|
| Pretrained Model | A model trained previously on a large dataset |
| Transfer Learning | Reusing knowledge from a previously trained model |
| Feature Extraction | Using pretrained layers as fixed feature extractors |
| Fine-Tuning | Updating pretrained weights for a new task |
| Frozen Layers | Layers whose weights are not updated during training |
| Trainable Layers | Layers whose weights are updated during training |
| ImageNet | A large-scale image dataset commonly used for pretraining |
| Classification Head | Final layers responsible for predicting output classes |
| Catastrophic Forgetting | Loss of previously learned knowledge during further training |

---

## 13. Conclusion

Pretrained CNN models are important because they allow us to reuse knowledge learned from large datasets instead of training a CNN from scratch.

The two major approaches are **Feature Extraction** and **Fine-Tuning**\.

Popular pretrained architectures include AlexNet, VGG, GoogLeNet, ResNet, MobileNet, DenseNet, and EfficientNet.

They are widely used in medical imaging, object detection, agriculture, autonomous vehicles, and many other computer vision applications.

**Key concept to remember\:** Transfer learning reuses previously learned knowledge, feature extraction keeps pretrained weights fixed, and fine-tuning updates pretrained weights to adapt the model to a new task.

---
