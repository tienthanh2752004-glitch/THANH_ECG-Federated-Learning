# ECG Classification Using Federated Learning

## 1. Overview

This project investigates federated learning (FL) for electrocardiogram (ECG) image classification using the PTB-XL dataset. It compares independently trained local CNNs with federated CNNs and pretrained deep learning architectures in terms of classification performance, convergence and communication cost.

## 2. Dataset

- Dataset: PTB-XL ECG images
- Input resolution: 128 × 128 pixels
- Patient-wise splitting: 70% training, 15% validation and 15% testing
- Training patients are partitioned into five disjoint clients.
- Patient identifiers are used for data partitioning, not as separate model input features.

| Split | Images |
|---|---:|
| Training | 14,991 |
| Validation | 3,206 |
| Testing | 3,197 |
| Total | 21,394 |

### Classification categories

| Label | Description |
|---|---|
| NORM | Normal ECG |
| MI | Myocardial Infarction |
| STTC | ST/T Change |
| CD | Conduction Disturbance |
| HYP | Hypertrophy |

## 3. Model Architectures

| Model | Training strategy | Pretrained weights |
|---|---|---|
| Local CNN | Five independent client models, without weight sharing | None |
| FL-CNN | Federated learning with FedAvg | None |
| FL-ResNet18 | Federated learning | ImageNet |
| FL-MobileNetV2 | Federated learning | ImageNet |
| FL-EfficientNet-B0 | Federated learning | ImageNet |

Local CNN is a client-only baseline, not a centralized model trained on the entire training set. FL-CNN uses the same CNN architecture and client partitioning to investigate the effect of collaborative training.

## 4. Experimental Configuration

| Parameter | Value |
|---|---|
| Number of clients | 5 |
| Local CNN training epochs | 20 per client |
| FL-CNN communication rounds | 20 |
| Local epochs per FL round | 1 |
| Aggregation | FedAvg (baseline) |
| Batch size | 64 |
| Optimizer | Adam |
| CNN learning rate | 0.0005 |
| Pretrained backbone learning rate | 0.0001 |
| Gaussian noise (training) | 0.03 |
| Random horizontal flip | Disabled |
| Dropout | 0.4 |
| Weight decay | 0.0001 |
| Independent runs | 10 |

Local CNN and the updated FL-CNN run without early stopping. The existing ResNet18 experiment uses early stopping. MobileNetV2 and EfficientNet-B0 additionally investigate Batch Normalization recalibration; these variants should be reported separately from standard FedAvg.

## 5. Evaluation Protocol

For each independent run, the checkpoint with the highest validation Macro F1-score is selected and evaluated on the held-out test set. Local CNN results are averaged across the five independent clients. Results are aggregated across ten runs. Final-epoch or final-round results are reported separately from best-checkpoint results.

Evaluation metrics include Accuracy, Macro Precision, Macro Recall, Macro F1-score, confusion matrices, training and validation loss, convergence and communication cost.

## 6. Experimental Results

### Best checkpoint — mean test performance (%)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Local CNN | 76.83 | 71.06 | 65.11 | 63.01 |
| FL-CNN | 72.19 | 63.28 | 57.62 | 56.51 |
| FL-ResNet18 | 100.00 | 100.00 | 100.00 | 100.00 |
| FL-MobileNetV2 | — | — | — | — |
| FL-EfficientNet-B0 | — | — | — | — |

### Final epoch / round 20 — mean test performance (%)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Local CNN | 65.08 | 54.24 | 51.40 | 47.13 |
| FL-CNN | 67.44 | 56.44 | 53.46 | 50.29 |

FL-CNN improves upon the earlier FL-CNN experiment (59.52% accuracy), and exceeds Local CNN at round/epoch 20 by 2.36 percentage points in accuracy. However, Local CNN remains superior under the best-checkpoint protocol. These results do not establish a general accuracy advantage for FL.

The reported ResNet18 result requires further investigation of potential label leakage and dataset artifacts. Patient-wise splitting alone does not rule out label leakage from image content. Missing MobileNetV2 and EfficientNet-B0 metrics are intentionally left blank pending verification. Different stopping policies must be considered when comparing results and communication costs.

## 7. Technologies and Usage

Python, PyTorch, Torchvision, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn and Kaggle Notebooks.

1. Open the desired notebook in Kaggle.
2. Attach the original PTB-XL image dataset using the paths specified in the notebook.
3. Enable a GPU and, if needed, internet access for pretrained weights.
4. Run the notebook cells in order.

Do not publish patient identifiers, identifiable ECG images or sensitive notebook outputs.

## 8. Research Status

Experimental comparison and investigation of potential data leakage are ongoing.

## 9. Author

**Nguyen Tien Thanh**

Research Topic: Federated Learning for ECG Classification
