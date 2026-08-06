# Artificial_nural_network_-ANN-
# ANN Classification and Regression Models

This repository contains two distinct Artificial Neural Network (ANN) pipelines built with PyTorch. It demonstrates how to handle two fundamentally different machine learning tasks:
1. **Classification** (using Principal Component Analysis for feature reduction).
2. **Regression** (predicting continuous numerical outputs).

---

## 📂 Project Structure

*   `ANN_CLASS.ipynb`: The Jupyter Notebook containing the PCA and classification model.
*   `Deep.ipynb`: The Jupyter Notebook containing the regression model.
*   `DateFruit_Dataset.csv`: The dataset used for the classification task.
*   `powerplant_data.csv`: The dataset used for the regression task.
*   `best_model.pth`: The saved PyTorch model weights from the regression training loop (generated after running)

---

## 📊 Datasets

Since the classification and regression tasks target completely different problems, this project utilizes two distinct datasets:

### 1. Classification Dataset (Date Fruit)
*   **File:** `DateFruit_Dataset.csv`
*   **Description:** This dataset contains morphological, shape, and color features extracted from different varieties of date fruits.
*   **Target Variable:** `Class` (7 distinct categories encoded using `LabelEncoder`).
*   **Features:** 34 numerical features (e.g., AREA, PERIMETER, MeanRR) reduced down to 3 principal components.

### 2. Regression Dataset (Power Plant)
*   **File:** `powerplant_data.csv`
*   **Description:** This dataset contains hourly average ambient environmental variables collected from a Combined Cycle Power Plant.
*   **Target Variable:** `PE` (Net hourly electrical energy output).
*   **Features:** 4 numerical features: Temperature (AT), Exhaust Vacuum (V), Ambient Pressure (AP), and Relative Humidity (RH).

---

## 🧠 Models and Methodology

### Task 1: Classification with PCA and ANN
To optimize our classification network, we apply **Principal Component Analysis (PCA)** to reduce the high-dimensional feature space before training.
*   **Preprocessing:** Data is standardized using `StandardScaler`, and labels are integer-encoded via `LabelEncoder`.
*   **Dimensionality Reduction:** PCA reduces the 34 original features down to exactly 3 principal components.
*   **ANN Architecture:** Built using PyTorch's `nn.Sequential`.
    *   Input Layer: 3 neurons (matching the PCA components).
    *   Hidden Layers: Two layers with 64 neurons each, using `ReLU` activation.
    *   Output Layer: 7 neurons corresponding to the 7 fruit classes.
*   **Training & Evaluation:** Uses `CrossEntropyLoss` and the `Adam` optimizer (learning rate = 0.01). The final model is evaluated primarily on its Accuracy.

### Task 2: Regression with ANN
A separate, custom ANN model is designed to predict continuous energy output based on the power plant data.
*   **Preprocessing:** Features are scaled using `StandardScaler` to ensure stable gradient descent.
*   **ANN Architecture:** 
    *   Input Layer: 4 neurons (matching the environmental features).
    *   Hidden Layers: Two layers with 6 neurons each, using `ReLU` activation.
    *   Output Layer: 1 neuron for continuous numerical prediction.
*   **Training & Evaluation:** Uses `MSELoss` (Mean Squared Error) and the `Adam` optimizer. The training loop spans 100 epochs and automatically saves the weights (`best_model.pth`) that yield the lowest validation loss. Performance is evaluated using testing MSE and R² Score.

---

## ⚙️ Installation and Requirements

To run the notebooks locally, ensure you have Python 3 installed along with the following libraries:

```bash
pip install pandas numpy scikit-learn torch torchvision torchaudio
