# Transfer Learning in Deep Learning (DL) – Detailed Notes

## 1. Introduction to Transfer Learning

**Transfer Learning** is a deep learning technique in which a model developed and trained for one task is reused as the starting point for a different but related task.

Normally, training a deep learning model from scratch requires\:

- A large amount of labeled training data.
- Significant computational resources.
- Long training time.
- Extensive parameter optimization.

However, in many real-world problems, collecting sufficient training data is difficult and expensive.

Transfer learning solves this problem by using the knowledge (features, patterns, and representations) learned by a previously trained model and transferring it to a new task.

**Example\:**

Suppose we have a CNN model trained on the ImageNet dataset to classify 1,000 different object categories.

The model has already learned to recognize\:

- Edges and corners.
- Shapes and textures.
- Object parts.
- Complex visual patterns.

Now, suppose we want to build a model that classifies images of cats and dogs.

Instead of training a CNN from scratch, we can reuse the pretrained model and modify its final classification layer to recognize only cats and dogs.

This is called transfer learning.
![](../images/cnn/Transfer_learning/transferred_learning.jpg)
![](../images/cnn/Transfer_learning/transfer_learning1.jpg)
![](../images/cnn/Transfer_learning/transfer_learning2.jpg)
## 2. Why Do We Need Transfer Learning?

Training deep learning models from scratch has several limitations.

### 1. Limited Training Data

Deep learning models generally require large datasets. In some applications, collecting thousands or millions of labeled images is difficult.

Transfer learning allows us to use knowledge from a model trained on a large dataset.

### 2. High Computational Cost

Training a deep neural network requires powerful GPUs, memory, and processing time.

Using a pretrained model reduces the amount of computation required.

### 3. Faster Training

Since the pretrained model has already learned useful features, we do not need to learn everything from the beginning.

### 4. Better Performance with Small Datasets

A pretrained model can often achieve better results than a model trained from scratch when the target dataset is small.

### 5. Reuse of Learned Features

Many deep learning tasks share similar features.

For example\:

- Image classification.
- Object detection.
- Face recognition.
- Medical image analysis.

A model trained on one image dataset may have learned useful features for another image-related task.

---

## 3. How Does Transfer Learning Work?

Transfer learning generally involves two tasks\:

1. **Source Task\:** The original task on which the model was trained.
2. **Target Task\:** The new task where we want to apply the pretrained model.

The model first learns knowledge from the source task. Then, we transfer that knowledge to the target task.

### Working process

**Step 1: Source Dataset**

Large dataset (e.g., ImageNet)

**Step 2: Pretrained Model**

Train CNN on the source dataset

CNN Feature Extraction Layers

Learned weights and features

**Step 3: Transfer Knowledge**

Reuse pretrained layers and their weights

**Step 4: Modify the Model**

Replace the original classification head with a new one

Pretrained CNN + New Classifier

**Step 5: Target Task**

Train on a smaller target dataset

**Output: Cat or Dog**

### Explanation of the process

**Step 1: Train a model on the source dataset**

A deep learning model is trained on a large dataset such as ImageNet.

**Step 2: Obtain a pretrained model**

After training, the model contains learned weights and biases that represent useful features.

**Step 3: Transfer the learned weights**

We reuse the convolutional layers and their learned parameters.

**Step 4: Replace the final classification layer**

The original output layer is replaced with a new layer suitable for the target task.

For example\:

- Original output: 1,000 classes.
- New output: 2 classes (Cat and Dog).

**Step 5: Train the model on the target dataset**

The modified model is trained using the new dataset.

---

## 4. Main Approaches to Transfer Learning

There are two major approaches to transfer learning in deep learning\:

1. Feature Extraction.
2. Fine-Tuning.

### A. Feature Extraction

Feature extraction is a transfer learning approach in which we use a pretrained model as a fixed feature extractor.

In this approach\:

- The pretrained model's learned layers are retained.
- The weights of pretrained layers are frozen.
- A new classification layer is added.
- Only the newly added layers are trained.

**What does freezing mean?**

Freezing a layer means preventing its weights and biases from being updated during backpropagation.

The model still performs forward propagation through the frozen layers, but their parameters remain unchanged.

**Example\:**

Suppose we use a pretrained CNN with the following architecture\:

**Convolutional Layers**

(Frozen)

Extract edges, shapes, textures and patterns

**Pooling / Feature Representation**

(Frozen)

**New Fully Connected Layer**

(Trainable)

**Output Layer**

(Trainable)

Cat / Dog

**Advantages\:**

- Requires less computational power.
- Faster training.
- Works well with small datasets.
- Reduces the risk of overfitting when data is limited.

**Disadvantages\:**

- Pretrained features cannot adapt to the new task.
- Performance may be limited if the source and target datasets are very different.

### B. Fine-Tuning

Fine-tuning is a transfer learning technique in which we reuse a pretrained model and allow some or all of its pretrained layers to be trained again on the target dataset.

Unlike feature extraction, fine-tuning updates the pretrained weights.

The model adapts its previously learned features to the new task.

**Working process\:**

1. Load a pretrained model.
2. Replace the original classification head.
3. Initially freeze the pretrained layers.
4. Train the new classification head.
5. Unfreeze some or all pretrained layers.
6. Train the model using a small learning rate.

**Early CNN Layers**

(Usually Frozen)

Basic features: edges and corners

**Deeper CNN Layers**

(Unfrozen / Trainable)

Task-specific patterns and features

**New Classification Head**

(Trainable)

Target task classes

**Advantages\:**

- Allows the model to adapt to the target dataset.
- Can achieve better performance when source and target domains differ moderately.
- Reuses previously learned knowledge.
- Often provides better results than feature extraction when sufficient target data is available.

**Disadvantages\:**

- Requires more computational resources.
- Takes more training time.
- Can cause overfitting with small datasets.
- A high learning rate may destroy useful pretrained weights. This is sometimes called *catastrophic forgetting*\.

### Feature Extraction vs Fine-Tuning

| Feature Extraction | Fine-Tuning |
|--------|--------|
| Pretrained layers are frozen. | Some or all pretrained layers are unfrozen. |
| Weights remain unchanged. | Pretrained weights are updated. |
| Only new layers are trained. | New and selected pretrained layers are trained. |
| Faster training. | Comparatively slower. |
| Requires less computation. | Requires more computation. |
| Useful with small datasets. | Useful when more target data is available. |

---

## 5. Pretrained Models Used in Transfer Learning

A pretrained model is a deep learning model that has already been trained on a large dataset and whose learned weights can be reused for another task.

Some popular pretrained CNN architectures include\:

**1\. VGG16**

- Developed by Oxford's Visual Geometry Group.
- Uses small 3×3 convolution filters.
- Contains 16 weight layers.
- Known for its simple and deep architecture.

---

**2\. ResNet50**

- Uses residual connections (skip connections).
- Helps train very deep neural networks.
- Reduces the vanishing gradient problem.
- Commonly used for image classification and feature extraction.

---

**3\. InceptionV3**

- Uses multiple convolution operations in parallel.
- Captures features at different scales.
- Uses computationally efficient factorized convolutions.

---

**4\. MobileNetV2**

- Designed for mobile and embedded devices.
- Uses depthwise separable convolutions.
- Requires fewer computational resources.

---

**5\. EfficientNet**

- Balances network depth, width and input resolution.
- Provides strong accuracy with computational efficiency.
- Available in different model sizes.

Other examples include DenseNet, Xception, ConvNeXt and modern vision transformers such as ViT.

---

## 6. Transfer Learning Using CNN – Practical Example

Let's understand transfer learning using a pretrained MobileNetV2 model.

**Problem\:** Build a binary image classifier to classify cats and dogs.

Instead of training a CNN from scratch, we use MobileNetV2 pretrained on ImageNet.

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
- `input_shape`\: Specifies the image dimensions.

### Step 3: Freeze the pretrained layers

```python
base_model.trainable = False
```

This ensures that pretrained weights are not updated during training.

### Step 4: Add a new classification head

```python
model = models.Sequential([
    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation="relu"),

    layers.Dropout(0.3),

    layers.Dense(1, activation="sigmoid")
])
```

Explanation\:

- `GlobalAveragePooling2D`\: Converts feature maps into a feature vector.
- `Dense(128)`\: Learns task-specific representations.
- `Dropout(0.3)`\: Helps prevent overfitting.
- `Dense(1)`\: Produces the binary classification output.

### Step 5: Compile the model

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="binary_crossentropy",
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

At this stage, only the newly added classification layers are trained.

### Step 7: Fine-tuning

After feature extraction, we can unfreeze some of the pretrained layers to improve performance.

```python
base_model.trainable = True

# Freeze the earlier layers
for layer in base_model.layers[:-30]:
    layer.trainable = False
```

Now, only the final 30 layers of MobileNetV2 are trainable.

Recompile the model with a smaller learning rate\:

```python
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
```

Train again\:

```python
history_fine = model.fit(
    train_ds,
    validation_data=validation_ds,
    epochs=5
)
```

**Important\:** Always recompile the model after changing layer trainability so the updated trainable parameters are reflected in the training process.

---

## 7. Factors to Consider When Applying Transfer Learning

Several factors influence the success of transfer learning.

### 1. Size of the Target Dataset

- Small dataset: Feature extraction is often a good starting point.
- Large dataset: Fine-tuning can help the model adapt better.

### 2. Similarity Between Source and Target Datasets

If both datasets are similar, pretrained features are more reusable.

For example\:

- ImageNet → Cats and Dogs: High feature relevance.
- ImageNet → Medical X-ray images: Some basic features may transfer, but deeper features may need substantial adaptation.

### 3. Learning Rate

Fine-tuning generally requires a smaller learning rate than training from scratch.

A high learning rate can significantly modify pretrained weights and destroy useful learned representations.

### 4. Model Architecture

The choice of pretrained architecture depends on\:

- Dataset size.
- Computational resources.
- Model complexity.
- Required accuracy.
- Deployment environment.

### 5. Overfitting

When the target dataset is small, fine-tuning too many layers may cause overfitting.

Techniques such as dropout, data augmentation, early stopping and weight regularization can help.

---

## 8. Advantages of Transfer Learning

1. **Reduced Training Time\:** Reuses previously learned weights instead of starting from random initialization.
2. **Less Training Data\:** Can produce good results even with relatively small datasets.
3. **Lower Computational Cost\:** Reduces the amount of computation required.
4. **Improved Performance\:** Uses knowledge learned from large and diverse datasets.
5. **Faster Development\:** Makes it easier to build deep learning applications.
6. **Knowledge Reusability\:** Learned features can be applied to multiple related tasks.

## 9. Disadvantages of Transfer Learning

1. **Domain Mismatch\:** A pretrained model may not perform well when the source and target datasets are very different.
2. **Negative Transfer\:** Transferring irrelevant knowledge can reduce the performance of the target model.
3. **Overfitting\:** Fine-tuning on a small dataset can cause overfitting.
4. **Computational Requirements\:** Fine-tuning large pretrained models may still require powerful GPUs.
5. **Dependency on Pretrained Models\:** The quality of the final model depends partly on the quality and suitability of the original pretrained model.
6. **Architecture Limitations\:** The original architecture may not be suitable for the target task.

---

## 10. Applications of Transfer Learning

**Medical Imaging**

Disease detection using X-rays, CT scans and MRI images.

**Autonomous Vehicles**

Road signs, pedestrians and vehicle detection.

**Face Recognition**

Face identification and verification systems.

**Agriculture**

Plant disease detection and crop classification.

**Remote Sensing**

Land-use classification and satellite image analysis.

**Natural Language Processing**

Text classification, sentiment analysis and language understanding.

---

## 11. Transfer Learning vs Training From Scratch

| Criteria | Transfer Learning | Training From Scratch |
|--------|--------|--------|
| Initial weights | Pretrained weights | Random weights |
| Dataset requirement | Often smaller | Usually larger |
| Training time | Less | More |
| Computation | Lower in many cases | Higher |
| Convergence | Usually faster | Usually slower |
| Performance | Often better with limited data | Depends heavily on dataset size |
| Knowledge | Reuses previous knowledge | Learns from the given dataset |

## 12. Important Terms in Transfer Learning

| Term | Meaning |
|--------|--------|
| Pretrained Model | A model already trained on a source dataset. |
| Source Domain | Original data distribution used for pretraining. |
| Target Domain | New data distribution where the model is applied. |
| Source Task | Original task performed by the pretrained model. |
| Target Task | New task to be performed. |
| Feature Extraction | Using pretrained layers without updating their weights. |
| Fine-Tuning | Updating some or all pretrained weights using target data. |
| Freezing | Preventing selected layers from updating their weights. |
| Unfreezing | Allowing selected layers to update their weights. |
| Negative Transfer | When transferred knowledge reduces target-task performance. |

---

## 13. Summary

Transfer learning is an important deep learning technique that allows us to reuse knowledge learned by a pretrained model for a new but related task.

It is particularly useful when\:

- The target dataset is small.
- Training from scratch is expensive.
- We need faster model development.
- A suitable pretrained model is available.

The two major approaches are\:

- **Feature Extraction\:** Freeze pretrained layers and train only the new classification head.
- **Fine-Tuning\:** Unfreeze selected pretrained layers and train them using a small learning rate.

The main idea is that instead of learning everything from scratch, we reuse previously learned knowledge to solve new problems efficiently.

---

## 14. Important Exam Questions

1. Define transfer learning. Explain its working process with a suitable diagram.
2. Explain feature extraction and fine-tuning in detail.
3. Differentiate between feature extraction and fine-tuning.
4. What is a pretrained model? Explain popular pretrained CNN architectures.
5. Explain the advantages and disadvantages of transfer learning.
6. Explain how transfer learning can be implemented using MobileNetV2.
7. Differentiate between transfer learning and training a deep learning model from scratch.

**Key concept to remember\:** Feature extraction keeps pretrained weights fixed, whereas fine-tuning allows pretrained weights to be updated to adapt the model to the new task.

---
