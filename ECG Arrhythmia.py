import os
import copy
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

# ==========================================
# 1. CONFIGURATION
# ==========================================


DATA_DIR = os.path.join("data", "raw")
TRAIN_CSV = os.path.join(DATA_DIR, "mitbih_train.csv")
TEST_CSV = os.path.join(DATA_DIR, "mitbih_test.csv")
PLOTS_DIR = os.path.join("results", "plots")
METRICS_DIR = os.path.join("results", "metrics")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEQ_LEN = 187
NUM_CLASSES = 5
CLASS_NAMES = ["N", "S", "V", "F", "Q"]
VAL_SPLIT_RATIO = 0.15

USE_DUMMY_DATA = False   # Automatically falls back to dummy data if CSVs are missing
NUM_CLIENTS = 5          # K
CLIENT_FRACTION = 1.0    # C
NUM_ROUNDS = 15          # R
LOCAL_EPOCHS = 2         # E
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
DIRICHLET_ALPHA = 0.5    # Lower = more skewed Non-IID


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. DATA LOADING & PREPROCESSING (Phase A)
# ==========================================


class ECGDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)  # (N, 1, seq_len)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def normalize_signals(X: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (X - mean) / std


def _generate_dummy_data(n_train=2000, n_test=500):
    rng = np.random.default_rng(SEED)
    t = np.linspace(0, 1, SEQ_LEN)

    def make_split(n):
        X = np.zeros((n, SEQ_LEN), dtype=np.float32)
        y = rng.integers(0, NUM_CLASSES, size=n)
        for i, label in enumerate(y):
            freq = 2 + label * 1.5
            X[i] = np.sin(2 * np.pi * freq * t) + 0.2 * rng.standard_normal(SEQ_LEN)
        return normalize_signals(X), y

    return make_split(n_train), make_split(n_test)


def load_ecg_data():
    if USE_DUMMY_DATA or not (os.path.exists(TRAIN_CSV) and os.path.exists(TEST_CSV)):
        if not USE_DUMMY_DATA:
            print(f"[Warning] CSVs not found in '{DATA_DIR}'. Using synthetic dummy data.")
        (X_train, y_train), (X_test, y_test) = _generate_dummy_data()
        return X_train, y_train, X_test, y_test

    print(f"Loading MIT-BIH dataset from '{DATA_DIR}'...")
    train_df = pd.read_csv(TRAIN_CSV, header=None)
    test_df = pd.read_csv(TEST_CSV, header=None)

    X_train = normalize_signals(train_df.iloc[:, :-1].values.astype(np.float32))
    y_train = train_df.iloc[:, -1].values.astype(np.int64)
    X_test = normalize_signals(test_df.iloc[:, :-1].values.astype(np.float32))
    y_test = test_df.iloc[:, -1].values.astype(np.int64)

    print(f"Loaded Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, y_train, X_test, y_test


def partition_data(X_train, y_train, partition_type="iid"):
    rng = np.random.default_rng(SEED)
    indices = np.arange(len(y_train))

    if partition_type == "iid":
        rng.shuffle(indices)
        client_indices = np.array_split(indices, NUM_CLIENTS)
    elif partition_type == "non_iid":
        client_indices = [[] for _ in range(NUM_CLIENTS)]
        for cls in np.unique(y_train):
            cls_idx = np.where(y_train == cls)[0]
            rng.shuffle(cls_idx)
            proportions = rng.dirichlet(np.repeat(DIRICHLET_ALPHA, NUM_CLIENTS))
            splits = (np.cumsum(proportions) * len(cls_idx)).astype(int)[:-1]
            for cid, shard in enumerate(np.split(cls_idx, splits)):
                client_indices[cid].extend(shard.tolist())
        client_indices = [np.array(idxs, dtype=int) for idxs in client_indices]
    else:
        raise ValueError("partition_type must be 'iid' or 'non_iid'")

    shards = []
    print(f"\n--- Client Partition ({partition_type.upper()}) ---")
    for cid, idxs in enumerate(client_indices):
        Xc, yc = X_train[idxs], y_train[idxs]
        if len(yc) > 10:
            X_tr, X_val, y_tr, y_val = train_test_split(
                Xc, yc, test_size=VAL_SPLIT_RATIO, random_state=SEED
            )
        else:
            X_tr, X_val, y_tr, y_val = Xc, Xc, yc, yc

        counts = {int(c): int(np.sum(yc == c)) for c in range(NUM_CLASSES)}
        print(f"Client {cid}: total={len(yc):5d} | classes={counts}")
        shards.append({"X_train": X_tr, "y_train": y_tr, "X_val": X_val, "y_val": y_val})
    return shards


# ==========================================
# 3. MODEL, CLIENT & SERVER (Phase B)
# ==========================================


class ECG1DCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class FederatedClient:
    def __init__(self, client_id, shard):
        self.client_id = client_id
        self.train_loader = DataLoader(
            ECGDataset(shard["X_train"], shard["y_train"]), batch_size=BATCH_SIZE, shuffle=True
        )
        self.num_samples = len(shard["y_train"])

    def train(self, global_model):
        model = copy.deepcopy(global_model).to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

        model.train()
        for _ in range(LOCAL_EPOCHS):
            for X_batch, y_batch in self.train_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(X_batch), y_batch)
                loss.backward()
                optimizer.step()

        return {k: v.cpu().clone() for k, v in model.state_dict().items()}, self.num_samples


def fedavg_aggregate(client_updates):
    total_samples = sum(n for _, n in client_updates)
    avg_state = copy.deepcopy(client_updates[0][0])
    for key in avg_state.keys():
        if avg_state[key].is_floating_point():
            avg_state[key] = sum(state[key] * (n / total_samples) for state, n in client_updates)
        else:
            avg_state[key] = client_updates[0][0][key].clone()
    return avg_state


# ==========================================
# 4. METRICS & PLOTTING (Phase C)
# ==========================================


def evaluate_model(model, test_loader):
    model.eval().to(DEVICE)
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            probs = F.softmax(model(X_batch.to(DEVICE)), dim=1).cpu().numpy()
            all_probs.append(probs)
            all_preds.append(np.argmax(probs, axis=1))
            all_labels.append(y_batch.numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }

    try:
        y_true_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
        metrics["roc_auc_ovr"] = float(roc_auc_score(y_true_bin, y_prob, multi_class="ovr", average="macro"))
        metrics["pr_auc_macro"] = float(average_precision_score(y_true_bin, y_prob, average="macro"))
    except ValueError:
        metrics["roc_auc_ovr"] = None
        metrics["pr_auc_macro"] = None

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    return metrics, cm


def plot_confusion_matrix(cm, title, filename):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, filename), dpi=150)
    plt.close()


def plot_curves(history, title, filename):
    rounds = [h["round"] for h in history]
    plt.figure(figsize=(7, 4.5))
    plt.plot(rounds, [h["accuracy"] for h in history], marker="o", label="Accuracy")
    plt.plot(rounds, [h["f1_macro"] for h in history], marker="s", label="Macro F1")
    plt.title(title)
    plt.xlabel("Round")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, filename), dpi=150)
    plt.close()


# ==========================================
# 5. RUNNERS
# ==========================================


def run_centralized(X_train, y_train, test_loader):
    set_seed()
    print(f"\n=== 1. Centralized Upper-Bound Baseline ({DEVICE}) ===")
    train_loader = DataLoader(ECGDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    model = ECG1DCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    total_epochs = NUM_ROUNDS * LOCAL_EPOCHS
    for epoch in range(1, total_epochs + 1):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
        if epoch % 5 == 0 or epoch == total_epochs:
            m, _ = evaluate_model(model, test_loader)
            print(f"Epoch {epoch:2d}/{total_epochs} | Acc: {m['accuracy']:.4f} | Macro F1: {m['f1_macro']:.4f}")

    final_metrics, cm = evaluate_model(model, test_loader)
    plot_confusion_matrix(cm, "Confusion Matrix - Centralized", "cm_centralized.png")
    return final_metrics


def run_federated(X_train, y_train, test_loader, partition_type):
    set_seed()
    print(f"\n=== Federated Learning: {partition_type.upper()} ({DEVICE}) ===")
    shards = partition_data(X_train, y_train, partition_type)
    clients = [FederatedClient(cid, s) for cid, s in enumerate(shards)]
    global_model = ECG1DCNN().to(DEVICE)
    history = []

    for r in range(1, NUM_ROUNDS + 1):
        rng = np.random.default_rng(SEED + r)
        num_sel = max(1, int(round(len(clients) * CLIENT_FRACTION)))
        selected = [clients[i] for i in rng.choice(len(clients), size=num_sel, replace=False)]

        updates = [client.train(global_model) for client in selected]
        global_model.load_state_dict(fedavg_aggregate(updates))

        m, _ = evaluate_model(global_model, test_loader)
        m["round"] = r
        history.append(m)
        print(f"Round {r:2d}/{NUM_ROUNDS} | Acc: {m['accuracy']:.4f} | Macro F1: {m['f1_macro']:.4f}")

    final_metrics, cm = evaluate_model(global_model, test_loader)
    plot_confusion_matrix(cm, f"Confusion Matrix - FL ({partition_type.upper()})", f"cm_fl_{partition_type}.png")
    plot_curves(history, f"FL ({partition_type.upper()}) - Accuracy & Macro F1", f"curves_fl_{partition_type}.png")
    return final_metrics


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_ecg_data()
    test_loader = DataLoader(ECGDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    results = {
        "centralized": run_centralized(X_train, y_train, test_loader),
        "federated_iid": run_federated(X_train, y_train, test_loader, "iid"),
        "federated_non_iid": run_federated(X_train, y_train, test_loader, "non_iid"),
    }

    out_path = os.path.join(METRICS_DIR, "all_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=4)

    print("\n================ FINAL SUMMARY ================")
    for name, m in results.items():
        print(
            f"{name:18s} | Acc: {m['accuracy']:.4f} | "
            f"Macro F1: {m['f1_macro']:.4f} | Weighted F1: {m['f1_weighted']:.4f}"
        )
    print(f"All metrics & plots saved inside 'results/'.")