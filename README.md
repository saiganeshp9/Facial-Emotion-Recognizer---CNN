  Facial Emotion Recognition using CNN

Project Overview

This project is a **Deep Learning-based Facial Emotion Recognition system** that detects human emotions from facial images using a Convolutional Neural Network (CNN).

The model is trained on the **FER2013 dataset** and can classify emotions such as:

* 😄 Happy
* 😢 Sad
* 😠 Angry
* 😨 Fear
* 😲 Surprise
* 😐 Neutral
* 🤢 Disgust

It supports both:

* 📷 Image-based prediction
* 🎥 Real-time webcam emotion detection (with smoothing)

---

## 🚀 Features

* ✅ CNN-based emotion classification
* ✅ Real-time webcam inference
* ✅ Prediction smoothing (reduces flickering)
* ✅ Class imbalance handling (weighted loss)
* ✅ Data augmentation for better generalization
* ✅ Training + validation pipeline
* ✅ Confusion matrix & performance metrics

---

## 🧠 Model Architecture

The model is built using a **Step-by-Step CNN pipeline**:

1. Convolution Layers (Feature Extraction)
2. ReLU Activation
3. Batch Normalization
4. Max Pooling
5. Fully Connected Layers
6. Softmax Output

---

## 🔁 Training Pipeline

* Dataset loading from Hugging Face
* Train/Validation split
* Image preprocessing (Resize, Normalize)
* Data augmentation:

  * Horizontal flip
  * Random transformations
* Loss Function: CrossEntropyLoss (with class weights)
* Optimizer: Adam
* Learning Rate Scheduler (optional tuning)
* Backpropagation & weight updates

---

## 📊 Dataset

* Dataset: **FER2013**
* Source: Hugging Face
* Training Samples: ~25,000
* Validation Samples: ~5,000
* Image Size: 48 × 48 (Grayscale)

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name

python -m venv .venv
.venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

---

## ▶️ How to Run

### 🔹 Train Model

```bash
python main.py
```

### 🔹 Run Webcam Emotion Detection

```bash
python webcam.py
```

---

## 📂 Project Structure

```
project/
│
├── src/
│   ├── dataset.py          # Dataset handling
│   ├── data_loader.py      # Load dataset (HuggingFace)
│   ├── train.py            # Training loop
│   ├── model.py            # CNN architecture
│   ├── transforms.py       # Image preprocessing
│   ├── utils.py            # Class weights, helpers
│   ├── smoother.py         # Prediction smoothing
│
├── outputs/
│   ├── model.pth           # Saved model
│
├── main.py                 # Main training script
├── webcam.py               # Real-time detection
└── README.md
```

---

## 📈 Performance

* Validation Accuracy: 65% (can be improved further)
* Improved stability using:

  * Prediction smoothing
  * Class weighting
  * Data augmentation

---

## 🧩 Key Techniques Used

### 🔹 1. Class Imbalance Handling

Rare emotions are given higher importance using **weighted loss**.

### 🔹 2. Prediction Smoothing

Uses a sliding window to stabilize predictions across frames:

* Reduces flickering
* Improves real-time output quality

### 🔹 3. Data Augmentation

Improves generalization and avoids overfitting.

---

## 📊 Evaluation

* Confusion Matrix
* Accuracy
* Class-wise performance analysis
* Weak emotion identification

---

## 🔮 Future Improvements

* 🔹 Use Transfer Learning (ResNet, EfficientNet)
* 🔹 Improve accuracy >75%
* 🔹 Deploy as web app (Flask/Streamlit)
* 🔹 Add face detection (Haar Cascade / MTCNN)
* 🔹 Mobile deployment

