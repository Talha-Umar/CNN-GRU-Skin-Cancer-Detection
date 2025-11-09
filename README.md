# 🧠 Enhancing Skin Cancer Detection with CNN–GRU Models  
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-API-red.svg)](https://keras.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A deep learning research project combining **Convolutional Neural Networks (CNN)** and **Gated Recurrent Units (GRU)** for automated skin cancer detection using **3D total body photography** and **clinical data**.

---

## 🚀 Overview  
This project proposes a **dual-stream CNN–GRU architecture** that fuses visual and clinical information for improved diagnostic accuracy.  
The CNN stream extracts **spatial image features**, while the GRU stream processes **tabular clinical metadata** to capture temporal dependencies.  
Both streams are fused before classification, enabling a more holistic diagnostic approach.

---

## 🏗️ Model Architecture  

**Dual-Stream CNN–GRU Pipeline**

1. **CNN Feature Extractor:** Pretrained architectures (InceptionV3, VGG19, ResNet152V2) are used to extract high-level image representations.  
2. **GRU Temporal Integrator:** Processes structured clinical metadata to model sequential dependencies.  
3. **Fusion Layer:** Combines CNN and GRU features for joint learning.  
4. **Fully Connected Classifier:** Uses dense and dropout layers, followed by a sigmoid output for binary classification.

<p align="center">
  <img src="plots/model_architecture.jpg" width="700" alt="CNN-GRU Dual-Stream Architecture">
</p>

---

## 📊 Experimental Results  

| Method | Accuracy (%) | F1 Score (%) | AUC (%) | Source |
|--------|---------------|--------------|----------|---------|
| CNN + ANN Hybrid Model | 68.0 | — | — | Singh et al. [32] |
| Ensemble Stacking | 92.0 | — | 97.0 | Alfi et al. [31] |
| DLCAL-SLDC | 98.5 | — | — | Adla et al. [21] |
| **ResNet152V2 + GRU (Ours)** | **99.4** | **99.0** | **99.6** | *This Study* |

Our proposed **CNN–GRU fusion model** achieves **99.4% accuracy**, **99% F1-score**, and **99.6% AUC**, outperforming existing state-of-the-art approaches.

---

## ⚙️ Implementation Details  

### 🧩 Data Processing  
- Input data: 3D total body photography and tabular clinical metadata  
- Image preprocessing with **OpenCV** and resizing to uniform dimensions  
- Metadata normalization and reshaping for GRU input  

### 🧠 Model Design  
- CNN base models initialized with **ImageNet weights**  
- GRU layers with 64 and 32 units  
- Fusion via concatenation layer  
- Adam optimizer with a learning rate of `0.0001`  
- Binary cross-entropy loss function  

### 🧮 Training Setup  
- Batch size: 32  
- Epochs: 50  
- Early stopping to prevent overfitting  
- Evaluation metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC  

---

## 🧰 Technologies Used  
- **Language:** Python 3.9+  
- **Libraries:** TensorFlow / Keras, NumPy, Pandas, OpenCV, Matplotlib, Seaborn  
- **Tools:** Jupyter Notebook, HDF5 Storage, Scikit-learn  

---

## 📈 Visualization Samples  

- **Accuracy & Loss Curves**
- **Confusion Matrix**
- **ROC Curve**
- **Precision–Recall Curve**

<p align="center">
  <img src="plots/training_evaluation.png" width="700" alt="Training and Evaluation Visuals">
</p>

---

## 🧑‍🔬 Authors  
- **Talha Umar** — Lead Developer / Research Contributor   

---
