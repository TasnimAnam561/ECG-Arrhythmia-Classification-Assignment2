# ECG-Arrhythmia-Classification-Assignment2

Assignment 2: Privacy-Preserving Federated Learning for ECG Arrhythmia Classification

## Project Overview

This project implements a privacy-preserving Federated Learning workflow to classify ECG arrhythmia heartbeats using healthcare time-series data without centralizing raw patient signals. The objective is to preprocess ECG signals, simulate realistic IID and Non-IID hospital/clinic data partitions, train a federated deep learning model using `FedAvg`, and evaluate its comparative performance against centralized and federated baselines using standardized classification metrics.

## Dataset Description

* **Dataset:** MIT-BIH Arrhythmia Database (compatible with `PTB-XL` and `ECG5000`)
* **Source:** `Kaggle` preprocessed beat-segmented CSV format / `PhysioNet`
* **Sequence Length:** 187 time steps per heartbeat
* **Features:** 1D ECG signal amplitude values representing individual heartbeats
* **Target Variable:** Multi-class Classification (5 heartbeat classes)
  * `0 (N)`: Normal beat
  * `1 (S)`: Supraventricular ectopic beat
  * `2 (V)`: Ventricular ectopic beat
  * `3 (F)`: Fusion beat
  * `4 (Q)`: Unknown beat

## Data Preprocessing & Federation Setup

1. **Signal Cleaning & Normalization:** Missing or corrupted samples are handled cleanly, and signal amplitudes are normalized using per-record z-score standardization (μ=0, σ=1).
2. **Client Partitioning (IID vs. Non-IID):** Training data is split across `K = 5` simulated clients with a held-out global test set:
   * **IID Split:** Uniformly distributed classes across all clients.
   * **Non-IID Split:** Skewed class distributions using a Dirichlet partition (`α = 0.5`).
3. **Local Train-Validation Split:** Each client's shard is split into 85% local training and 15% local validation sets to prevent leaking the global test set.

## Model Architecture & Baselines

* **Centralized Upper-Bound:** Lightweight `1D-CNN` trained on pooled training data as a reference benchmark.
* **Federated Model (IID):** `1D-CNN` trained with `FedAvg` over `R = 15` communication rounds (`E = 2` local epochs, `C = 1.0`).
* **Federated Model (Non-IID):** Same `1D-CNN` architecture and round budget trained on Dirichlet-skewed client data.

## Evaluation Metrics & Results

* **Accuracy:** Overall proportion of correct predictions across all heartbeat classes.
* **Precision (Macro & Weighted):** True positives relative to total predicted positives.
* **Recall (Macro & Weighted):** Ability of the model to correctly identify each arrhythmia class.
* **F1-Score (Macro & Weighted):** Harmonic mean of Precision and Recall (emphasizing **Macro F1** for minority arrhythmia classes).
* **ROC-AUC (OvR) & PR-AUC (Macro):** Threshold-independent ranking metrics for multi-class evaluation.

## Model Performance Summary

Visual comparisons, confusion matrices, and round-by-round learning curves are stored in the `results/plots/` directory (`cm_centralized.png`, `cm_fl_iid.png`, `cm_fl_non_iid.png`, `curves_fl_iid.png`, `curves_fl_non_iid.png`), and numerical logs are saved in `results/metrics/all_results.json`.


**Project Overview:**
          This project implements a privacy-preserving Federated Learning workflow to classify ECG arrhythmia heartbeats using healthcare time-series data without centralizing raw patient signals. The objective is to preprocess ECG signals, simulate realistic IID and Non-IID hospital/clinic data partitions, train a federated deep learning model using FedAvg, and evaluate its comparative performance against centralized and federated baselines using standardized classification metrics.



**Dataset Description:**
Dataset: MIT-BIH Arrhythmia Database (default; compatible with PTB-XL and ECG5000)
Source: Kaggle preprocessed beat-segmented CSV format / PhysioNet
Sequence Length: 187 time steps per heartbeat
Features: 1D ECG signal amplitude values representing individual heartbeats
Target Variable: Multi-class Classification (5 heartbeat classes)
                 0 (N): Normal beat
                 1 (S): Supraventricular ectopic beat
                 2 (V): Ventricular ectopic beat
                 3 (F): Fusion beat
                 4 (Q): Unknown beat



**Data Preprocessing & Federation Setup:**
1. Signal Cleaning & Normalization: Missing or corrupted samples are handled cleanly, and signal amplitudes are normalized using per-record z-score standardization ($\mu=0, \sigma=1$) to ensure uniform scaling across recordings.
2. Client Partitioning (IID vs. Non-IID): The training data is split across $K = 5$ simulated clients (hospitals/clinics) while keeping a held-out global test set:
         IID Split: Uniformly distributed classes across all clients.
         Non-IID Split: Skewed class distributions using a Dirichlet partition ($\alpha = 0.5$) to reflect real-world hospital class imbalance.
3. Local Train-Validation Split: Each client's local shard is further split into 85% local training and 15% local validation sets to monitor client-side behavior without leaking the global test set.



**Model Architecture & Baselines:**
      A lightweight 1D Convolutional Neural Network (1D-CNN) is implemented in PyTorch for 1D ECG signal classification and trained across the following baselines:
Centralized Upper-Bound: 1D-CNN trained on pooled training data to establish a reference benchmark.
Federated Model (IID): 1D-CNN trained across clients with FedAvg weighted aggregation over $R = 15$ communication rounds ($E = 2$ local epochs per round, participation fraction $C = 1.0$).
Federated Model (Non-IID): Same 1D-CNN architecture and round budget trained on Dirichlet-skewed client data to evaluate the impact of data heterogeneity. 



**Evaluation Metrics & Results:**
       Models are evaluated on the held-out global test set across rounds and at final convergence using standard multi-class classification metrics:
1. Accuracy: Overall proportion of correct predictions across all heartbeat classes.
2. Precision (Macro & Weighted): True positives relative to total predicted positives.
3. Recall (Macro & Weighted): Ability of the model to correctly identify each arrhythmia class.
4. F1-Score (Macro & Weighted): Harmonic mean of Precision and Recall, emphasizing Macro F1 so minority arrhythmia classes 5. are not masked by majority normal beats.
6. ROC-AUC (OvR) & PR-AUC (Macro): Threshold-independent ranking metrics for multi-class one-vs-rest evaluation.



**Model Performance Summary:**
Visual comparisons, confusion matrices, and round-by-round Accuracy/Macro F1 curves are stored in the results/plots/ directory (e.g., cm_centralized.png, cm_fl_iid.png, cm_fl_non_iid.png, curves_fl_iid.png, curves_fl_non_iid.png), and numerical logs are saved in results/metrics/all_results.json.
