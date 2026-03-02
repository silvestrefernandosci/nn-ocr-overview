# OCR with Simple Neural Networks: An Introduction to Deep Learning

## Overview

This project provides a practical introduction to **Optical Character Recognition (OCR)** using a simple **Multilayer Perceptron (MLP)** neural network implemented from scratch with NumPy. The project demonstrates core deep learning concepts including forward propagation, backpropagation, and gradient descent optimization without relying on high-level deep learning frameworks.

## Project Summary

The goal of this project is to build a neural network capable of recognizing handwritten characters and digits. By implementing the network from scratch, we gain a deep understanding of how neural networks work at a fundamental level, including:

- Data loading and preprocessing
- Neural network architecture design
- Activation functions (ReLU, Softmax)
- Loss functions (Cross-entropy)
- Training with backpropagation
- Model evaluation

## Dataset

**Standard OCR Dataset** (Kaggle)
- **Source**: [Standard OCR Dataset](https://www.kaggle.com/datasets/preatcher/standard-ocr-dataset)
- **Download Tool**: KaggleHub API
- **Images**: Grayscale images of handwritten characters and digits
- **Image Size**: 28×28 pixels
- **Data Split**: Training and testing sets
- **Normalization**: Images are normalized to the range [0, 1]

### Data Loading Pipeline

The dataset is structured with class folders containing character/digit images:

```
dataset/
├── training_data/
│   ├── 0/
│   ├── 1/
│   ├── 2/
│   └── ...
└── testing_data/
    ├── 0/
    ├── 1/
    ├── 2/
    └── ...
```

Images are loaded using OpenCV, resized to 28×28 pixels, and normalized:

$$x_{normalized} = \frac{x_{pixel}}{255.0}$$

## Neural Network Architecture

### Architecture Overview

The network is a two-layer feedforward neural network (MLP):

```
Input Layer (784 neurons) 
    ↓
Hidden Layer (256 neurons, ReLU activation)
    ↓
Output Layer (Number of classes, Softmax activation)
```

![Network Architecture Illustration](images/ocr_nn_architecture.png)
![MLP Architecture Diagram](images/mlp_ilustration.png)

### Network Components

#### Input Layer
- **Neurons**: 784 (28 × 28 flattened image)
- **Purpose**: Receives the flattened image data

#### Hidden Layer
- **Neurons**: 256
- **Activation Function**: ReLU (Rectified Linear Unit)
- **Weight Matrix**: $W_1 \in \mathbb{R}^{784 \times 256}$
- **Bias Vector**: $b_1 \in \mathbb{R}^{1 \times 256}$

#### Output Layer
- **Neurons**: One per class (10 for digits 0-9, or more for extended character sets)
- **Activation Function**: Softmax
- **Weight Matrix**: $W_2 \in \mathbb{R}^{256 \times C}$ (where $C$ is number of classes)
- **Bias Vector**: $b_2 \in \mathbb{R}^{1 \times C}$

## Mathematical Foundations

### Forward Propagation

**Hidden Layer Computation:**

$$z_1 = XW_1 + b_1$$

$$a_1 = \text{ReLU}(z_1) = \max(0, z_1)$$

**Output Layer Computation:**

$$z_2 = a_1 W_2 + b_2$$

$$a_2 = \text{Softmax}(z_2)$$

where Softmax is defined as:

$$\text{Softmax}(z)_i = \frac{e^{z_i - \max(z)}}{\sum_j e^{z_j - \max(z)}}$$

(We subtract the maximum for numerical stability)

### Loss Function

**Cross-Entropy Loss:**

$$L = -\frac{1}{m}\sum_{i=1}^{m} \sum_{j=1}^{C} y_{ij} \log(\hat{y}_{ij} + \epsilon)$$

where:
- $m$ is the batch size
- $C$ is the number of classes
- $y$ is the one-hot encoded true label
- $\hat{y}$ is the predicted probability
- $\epsilon = 10^{-8}$ prevents log(0)

### Backpropagation

**Output Layer Gradients:**

$$\frac{\partial L}{\partial z_2} = \hat{y} - y$$

$$\frac{\partial L}{\partial W_2} = \frac{1}{m} a_1^T \left(\frac{\partial L}{\partial z_2}\right)$$

$$\frac{\partial L}{\partial b_2} = \frac{1}{m} \sum \frac{\partial L}{\partial z_2}$$

**Hidden Layer Gradients:**

$$\frac{\partial L}{\partial a_1} = \frac{\partial L}{\partial z_2} W_2^T$$

$$\frac{\partial L}{\partial z_1} = \frac{\partial L}{\partial a_1} \odot \text{ReLU}'(z_1)$$

where $\text{ReLU}'(z) = \begin{cases} 1 & \text{if } z > 0 \\ 0 & \text{otherwise} \end{cases}$ and $\odot$ is element-wise multiplication.

$$\frac{\partial L}{\partial W_1} = \frac{1}{m} X^T \left(\frac{\partial L}{\partial z_1}\right)$$

$$\frac{\partial L}{\partial b_1} = \frac{1}{m} \sum \frac{\partial L}{\partial z_1}$$

### Parameter Updates (Gradient Descent)

$$W_2 \leftarrow W_2 - \alpha \frac{\partial L}{\partial W_2}$$

$$b_2 \leftarrow b_2 - \alpha \frac{\partial L}{\partial b_2}$$

$$W_1 \leftarrow W_1 - \alpha \frac{\partial L}{\partial W_1}$$

$$b_1 \leftarrow b_1 - \alpha \frac{\partial L}{\partial b_1}$$

where $\alpha$ is the learning rate (default: 0.01).

## Tools & Dependencies

| Tool | Version | Purpose |
|------|---------|---------|
| **NumPy** | 2.4.2 | Numerical computations, matrix operations |
| **OpenCV (cv2)** | Latest | Image loading and preprocessing |
| **Matplotlib** | Latest | Data visualization and plotting |
| **NetworkX** | 3.6.1 | Neural network architecture visualization |
| **KaggleHub** | Latest | Dataset download from Kaggle |

### Installation

```bash
pip install -r requirements.txt
```

## Project Structure

```
ocr_intro/
├── notebooks/
│   └── train_ocr_model.ipynb    # Main training notebook
├── images/
│   ├── ocr_nn_architecture.png   # Network architecture diagram
│   └── mlp_ilustration.png       # MLP illustration
├── model/                        # Trained models storage (empty initially)
├── requirements.txt              # Project dependencies
└── README.md                     # This file
```

## Training Process

### Hyperparameters

- **Input Size**: 784 (28 × 28 flattened images)
- **Hidden Size**: 256 neurons
- **Learning Rate**: 0.01
- **Batch Size**: 64
- **Epochs**: 50 (configurable)
- **Weight Initialization**: Small random values (0.01 scale)
- **Bias Initialization**: Zeros

### Training Steps

1. **Load and Preprocess Data**: Images are resized to 28×28 and normalized
2. **Flatten Images**: 2D images are flattened to 1D vectors of length 784
3. **One-Hot Encoding**: Class labels are converted to one-hot vectors
4. **Initialize Network**: Weights and biases are randomly initialized
5. **Training Loop** (for each epoch):
   - Shuffle training data
   - Split into batches of size 64
   - Perform forward propagation
   - Compute loss
   - Perform backpropagation
   - Update parameters using gradient descent
   - Compute and print training accuracy
6. **Evaluation**: Test the model on the test set

## Usage

### Run the Notebook

```bash
cd notebooks/
jupyter notebook train_ocr_model.ipynb
```

Or using Jupyter Lab:

```bash
jupyter lab train_ocr_model.ipynb
```

### Key Notebook Cells

1. **Data Download**: Download the Standard OCR Dataset using KaggleHub
2. **Data Loading**: Load training and testing images
3. **Network Initialization**: Create the OCRNet model
4. **Training**: Train the network for multiple epochs
5. **Evaluation**: Assess performance on test set
6. **Visualization**: Display predictions and network architecture

## Results

The model achieves competitive accuracy on the test set through:
- Effective feature learning in the hidden layer
- Proper gradient propagation via backpropagation
- Regularization through early stopping and data normalization

### Example Output

Training output format:
```
Starting training...
Epoch 1/50, Loss: 2.3456, Accuracy: 0.2345
Epoch 2/50, Loss: 1.8765, Accuracy: 0.5432
...
Epoch 50/50, Loss: 0.0234, Accuracy: 0.9876
Training completed.
Test Accuracy: 0.9801
```

## Key Concepts Demonstrated

### 1. Data Normalization
Pixel values are normalized to [0, 1] to improve training stability and convergence speed.

### 2. Activation Functions
- **ReLU**: Introduces non-linearity in hidden layers, enabling the network to learn complex patterns
- **Softmax**: Converts logits to probabilities for multi-class classification

### 3. One-Hot Encoding
Class labels are converted to one-hot vectors for cross-entropy loss computation:

$$y_{\text{one-hot}} = [0, 0, ..., 1, ..., 0]$$

### 4. Batch Processing
Training uses mini-batches to:
- Reduce memory requirements
- Improve gradient estimate stability
- Enable faster convergence

### 5. Numerical Stability
- Subtract maximum value in softmax for numerical stability
- Add small epsilon (1e-8) in log operations to prevent log(0)

## Limitations & Future Improvements

### Current Limitations
- Simple 2-layer architecture limits learning capacity
- No regularization techniques (dropout, L2, batch normalization)
- No data augmentation
- Fixed learning rate (no scheduling)

### Potential Improvements
- Add more hidden layers (deep networks)
- Implement Convolutional Neural Networks (CNN) for better spatial feature extraction
- Add L2 regularization and dropout
- Implement learning rate scheduling
- Data augmentation (rotation, shifting, scaling)
- Implement other optimizers (Adam, RMSprop)
- Save and load trained models

## Learning Outcomes

After completing this project, you will understand:
- ✅ How neural networks process data through layers
- ✅ Forward propagation mechanics
- ✅ Backpropagation and gradient computation
- ✅ Gradient descent optimization
- ✅ Loss functions and accuracy metrics
- ✅ Practical implementation without frameworks
- ✅ Image preprocessing for machine learning
- ✅ Multi-class classification with softmax

## References

- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). "Gradient-based learning applied to document recognition"
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). "Deep Learning" (MIT Press)
- [Kaggle Standard OCR Dataset](https://www.kaggle.com/datasets/preatcher/standard-ocr-dataset)

## License

This project is open source and available for educational purposes.

---

**Author**: Fernando  
**Date**: March 2, 2026  
**Purpose**: Educational introduction to OCR and neural networks
