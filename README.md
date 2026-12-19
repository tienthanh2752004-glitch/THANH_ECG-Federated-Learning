# ECG Classification Using Federated Learning

## 1. Overview

This project investigates the application of Federated Learning
(FL) and Deep Learning for electrocardiogram (ECG) image
classification using the PTB-XL dataset.

The objective is to compare classification performance,
convergence behavior, and communication costs across different
deep learning architectures.

## 2. Dataset

- Dataset: PTB-XL
- Input: ECG images without grid
- Image resolution: 128 × 128
- Total images after preprocessing: 21,394
- Total patients: 18,621
- Data splitting: Patient-wise split

| Dataset | Images | Patients |
|---------|-------:|---------:|
| Training | 14,991 | 13,034 |
| Validation | 3,206 | 2,793 |
| Testing | 3,197 | 2,794 |
| Total | 21,394 | 18,621 |

## 3. Classification Categories

| Label | Description |
|-------|-------------|
| NORM | Normal ECG |
| MI | Myocardial Infarction |
| STTC | ST/T Change |
| CD | Conduction Disturbance |
| HYP | Hypertrophy |

## 4. Model Architectures

| Model | Learning Strategy | Pretrained |
|-------|-------------------|------------|
| Local CNN | Centralized Learning | No |
| FL-CNN | Federated Learning | No |
| FL-ResNet18 | Federated Learning | ImageNet |
| FL-MobileNetV2 | Federated Learning | ImageNet |
| FL-EfficientNet-B0 | Federated Learning | ImageNet |

## 5. Experimental Configuration

| Parameter | Value |
|-----------|-------|
| Aggregation Algorithm | FedAvg |
| Number of Clients | 5 |
| Communication Rounds | Up to 20 |
| Local Epochs | 1 |
| Batch Size | 64 |
| Optimizer | Adam |
| Loss Function | Cross-Entropy Loss |
| Gaussian Noise | 0.03 |
| Dropout | 0.4 |
| Weight Decay | 0.0001 |
| Independent Runs | 10 |
| Train / Validation / Test | 70% / 15% / 15% |

## 6. Evaluation Metrics

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-Score
- Confusion Matrix
- Training and Validation Loss
- Convergence Rate
- Communication Cost

## 7. Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Kaggle Notebook

## 8. Research Status

Experimental evaluation and investigation of potential
data leakage are ongoing.

## 9. Author

**Nguyen Tien Thanh**

Research Topic: Federated Learning for ECG Classification
