---

# 😷 Face Mask Detection System using Deep Learning

## 📌 Overview

This project implements a **computer vision–based face mask detection system** designed to classify **mask-wearing compliance** in real-world images.
The system identifies whether a person is:

* ✅ Wearing a mask correctly (`with_mask`)
* ❌ Not wearing a mask (`without_mask`)
* ⚠️ Wearing a mask incorrectly (`incorrect_mask`)

The project explores two modeling approaches and evaluates their suitability for **real-world deployment scenarios**:

1. A **custom CNN** trained from scratch (baseline)
2. A **transfer learning approach** using a pre-trained **ResNet50V2** model

The focus is not only on accuracy, but also on **robust evaluation, error analysis, and model selection trade-offs**.

---

## 🎯 Objectives

* Build a baseline CNN for face mask classification
* Apply transfer learning using a state-of-the-art pre-trained model
* Compare models using standard classification metrics
* Analyze misclassified samples to understand failure patterns
* Provide guidance for **model selection in deployment contexts**

---

## 📂 Dataset

### 🔗 Source

* Kaggle: **Face Mask Dataset (FMD)**
  [https://www.kaggle.com/datasets/shiekhburhan/face-mask-dataset](https://www.kaggle.com/datasets/shiekhburhan/face-mask-dataset)

### 📊 Dataset Statistics

| Split      | Images     | Percentage |
| ---------- | ---------- | ---------- |
| Training   | 10,465     | ~72%       |
| Validation | 1,163      | ~8%        |
| Test       | 2,908      | ~20%       |
| **Total**  | **14,536** | **100%**   |

### 🏷️ Classes

* `with_mask`
* `without_mask`
* `incorrect_mask`

A **stratified train/validation/test split** was applied to preserve class distribution and ensure reliable evaluation.

---

## 🧠 Model Architectures

### 🔹 Model 1: Custom CNN (Baseline)

A lightweight CNN trained from scratch to establish a performance baseline.

**Key characteristics**

* Input size: `96 × 96 × 3`
* Two convolutional blocks with Batch Normalization and ReLU
* Dropout for regularization
* Fully connected classification head with Softmax output

This model prioritizes **simplicity and efficiency**, making it suitable for constrained environments.

---

### 🔹 Model 2: Transfer Learning (ResNet50V2)

A high-capacity model leveraging pre-trained ImageNet features.

**Key characteristics**

* Backbone: **ResNet50V2 (ImageNet pre-trained)**
* Input size: `224 × 224`
* Backbone frozen (feature extraction)
* Custom classification head:

  * Global Average Pooling
  * Dense layer with dropout
  * Softmax output layer

**Data Augmentation**

* Random Flip
* Random Rotation
* Random Zoom
* Random Contrast
* Random Translation
* Random Brightness

This approach aims to improve **generalization and robustness** in diverse visual conditions.

---

## 🏋️ Training Pipeline

* Optimizer: **Adam**
* Loss function: **Sparse Categorical Crossentropy**
* Callbacks:

  * ModelCheckpoint
  * EarlyStopping
  * ReduceLROnPlateau
  * CSVLogger

All training and evaluation settings are configurable via Python dictionaries to support reproducibility and experimentation.

---

## 📈 Experimental Results

### 🔬 Test Set Performance

| Model                              | Accuracy   | Precision (Macro) | Recall (Macro) | F1-score (Macro) |
| ---------------------------------- | ---------- | ----------------- | -------------- | ---------------- |
| Custom CNN                         | 95.91%     | 95.88%            | 95.89%         | 95.88%           |
| **Transfer Learning (ResNet50V2)** | **98.01%** | **98.02%**        | **98.00%**     | **98.01%**       |

---

## 📊 Result Analysis

* The **ResNet50V2-based model** consistently outperformed the custom CNN across all metrics.
* Transfer learning reduced the number of misclassified samples by more than **50%** compared to the baseline.
* Performance gains were particularly noticeable for visually ambiguous cases such as distinguishing between `with_mask` and `incorrect_mask`.

These results demonstrate the effectiveness of leveraging pre-trained representations for real-world vision tasks.

---

## 🚀 Deployment Considerations

* **ResNet50V2-based model**
  Preferred when accuracy and robustness are the primary requirements.

* **Custom CNN**
  Suitable for environments with limited computational resources where a lightweight model is required.

This trade-off analysis supports informed model selection depending on deployment constraints.

---

## ❌ Failure Case Analysis

Despite strong overall performance, both models exhibit similar failure patterns:

* **Class ambiguity:**
  Subtle visual differences between `with_mask` and `incorrect_mask` remain challenging.
* **Occlusions:**
  Hands, microphones, scarves, or other objects covering the lower face can lead to incorrect predictions.
* **Low image quality:**
  Blurry, low-resolution, or poorly illuminated images reduce classification reliability.

Misclassified samples were automatically saved and reviewed to better understand these limitations.

These failure cases highlight the importance of robust preprocessing and the potential need for temporal or multi-view information in safety-critical applications.

---

## ▶️ How to Run

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/ngnkhanhly/face-mask-detection.git
cd face-mask-detection
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

> 📌 When running on **Google Colab**, dependencies are automatically installed in the first notebook cell.

---

### 3️⃣ Run the Main Notebook

#### 🔹 Google Colab (Recommended)

1. Upload the project folder to Google Drive
2. Open `notebook/main.ipynb`
3. Set:

```python
USE_COLAB = True
```

4. Run all cells from top to bottom

---

#### 🔹 Local Execution

1. Launch Jupyter Notebook:

```bash
jupyter notebook
```

2. Open `main.ipynb`
3. Set:

```python
USE_COLAB = False
```

4. Run the entire notebook

---

## 🧾 Project Structure

```text
face-mask-detection/
│
├── src/
│   ├── data.py
│   ├── models.py
│   ├── train.py
│   └── evaluate.py
│
├── artifacts/
│   ├── models/
│   └── logs/
│
├── results/
│   ├── plots/
│   ├── misclassified/
│   └── metrics.csv
│
├── notebook/
│   └── main.ipynb
│
├── requirements.txt
└── README.md
```

---

## ✅ Conclusion

This project demonstrates how **transfer learning** can significantly improve performance in a practical computer vision task.
By combining systematic evaluation, failure analysis, and deployment-oriented reasoning, the system provides a solid foundation for real-world face mask detection applications.

---

## 🔮 Future Work

* Fine-tuning deeper backbone layers
* Dataset label refinement
* Incorporating more challenging negative samples
* Extending the system toward real-time inference (OpenCV / edge devices)

---

## 👨‍💻 Author

**Ly Nguyen**
Purpose: Computer Vision System Development & Evaluation

---
