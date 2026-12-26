import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, Subset

def load_mitbih(train_path, test_path):
    train_df = pd.read_csv(train_path, header=None)
    test_df = pd.read_csv(test_path, header=None)

    X_train = train_df.iloc[:, :-1].values.astype(np.float32)
    y_train = train_df.iloc[:, -1].values.astype(np.int64)
    X_test = test_df.iloc[:, :-1].values.astype(np.float32)
    y_test = test_df.iloc[:, -1].values.astype(np.int64)

    # Global z-score normalization (fit only on train)
    mean, std = X_train.mean(), X_train.std() + 1e-8
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    # Add channel dimension for 1D-CNN: (N, 1, 187)
    X_train = X_train[:, np.newaxis, :]
    X_test = X_test[:, np.newaxis, :]

    return TensorDataset(torch.tensor(X_train), torch.tensor(y_train)), \
           TensorDataset(torch.tensor(X_test), torch.tensor(y_test)), y_train

def partition_iid(y_train, num_clients=5, seed=42):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y_train))
    return [arr.tolist() for arr in np.array_split(indices, num_clients)]

def partition_non_iid_dirichlet(y_train, num_clients=5, alpha=0.5, seed=42):
    rng = np.random.default_rng(seed)
    num_classes = len(np.unique(y_train))
    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        idx_c = np.where(y_train == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        # Split class indices according to Dirichlet proportions
        splits = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        for client_id, split in enumerate(np.split(idx_c, splits)):
            client_indices[client_id].extend(split.tolist())

    for cid in range(num_clients):
        rng.shuffle(client_indices[cid])
    return client_indices



class ECG1DCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))



import copy

from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, confusion_matrix
)

def train_local(model, dataloader, epochs=2, lr=1e-3, device="cpu"):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

    return copy.deepcopy(model.state_dict())

def fedavg_aggregate(client_states, client_sizes):
    total_samples = sum(client_sizes)
    avg_state = copy.deepcopy(client_states[0])

    for key in avg_state.keys():
        if avg_state[key].is_floating_point():
            avg_state[key] = sum(
                (size / total_samples) * state[key].float()
                for state, size in zip(client_states, client_sizes)
            ).to(avg_state[key].dtype)
        else:
            # For non-float buffers (e.g., BatchNorm num_batches_tracked)
            avg_state[key] = client_states[0][key]
    return avg_state

@torch.no_grad()
def evaluate_global(model, test_loader, device="cpu"):
    model.eval()
    all_preds, all_probs, all_labels = [], [], []

    for x, y in test_loader:
        logits = model(x.to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)

        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(y.numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)

    acc = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    auc_ovr = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    cm = confusion_matrix(y_true, y_pred)

    return {
        "acc": acc,
        "precision_macro": p_macro, "recall_macro": r_macro, "f1_macro": f1_macro,
        "precision_weighted": p_wt, "recall_weighted": r_wt, "f1_weighted": f1_wt,
        "roc_auc_macro_ovr": auc_ovr,
        "confusion_matrix": cm
    }
