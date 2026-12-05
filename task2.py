
import copy
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

SEED = 42
CSV_PATH = "breast_cancer.csv"   # replace with the trainer's CSV if provided
TARGET_COL = "target"
BATCH_SIZE = 32
EPOCHS = 40
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 7                     # early-stopping patience (epochs)
MODEL_PATH = "mlp_state_dict.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed()


if not os.path.exists(CSV_PATH):
    bc = load_breast_cancer(as_frame=True)
    df_full = bc.frame                    # 30 feature columns + "target"
    df_full.to_csv(CSV_PATH, index=False)
    print(f"Wrote {CSV_PATH} ({df_full.shape[0]} rows, {df_full.shape[1]} cols)")

df = pd.read_csv(CSV_PATH)
train_df, val_df = train_test_split(
    df, test_size=0.2, stratify=df[TARGET_COL], random_state=SEED
)

feature_cols = [c for c in df.columns if c != TARGET_COL]
scaler = StandardScaler().fit(train_df[feature_cols])   # fit on TRAIN only (no leakage)

class CsvDataset(Dataset):
    """Tabular dataset from a DataFrame/CSV with an already-fitted scaler."""

    def __init__(self, data, target_col: str, scaler: StandardScaler):
        if isinstance(data, str):            # allow a CSV path too
            data = pd.read_csv(data)
        X = data.drop(columns=[target_col]).values.astype(np.float32)
        y = data[target_col].values.astype(np.float32)
        X = scaler.transform(X).astype(np.float32)
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y).unsqueeze(1)   # shape (N, 1) for BCEWithLogitsLoss

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


train_ds = CsvDataset(train_df, TARGET_COL, scaler)
val_ds = CsvDataset(val_df, TARGET_COL, scaler)

g = torch.Generator().manual_seed(SEED)
train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=g,
    # BatchNorm1d fails on a batch of size 1 in train mode; drop only in that edge case
    drop_last=(len(train_ds) % BATCH_SIZE == 1),
)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)} | "
      f"Features: {train_ds.X.shape[1]}")


class MLP(nn.Module):
    def __init__(self, in_features: int, hidden=(64, 32), dropout: float = 0.3):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))      # single logit for binary classification
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def count_parameters(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


n_features = train_ds.X.shape[1]
model = MLP(n_features).to(DEVICE)
print(model)
total, trainable = count_parameters(model)
print(f"Total parameters: {total:,} | Trainable: {trainable:,}")

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader):
    """Returns (mean loss, accuracy, all logits) with the model in eval mode."""
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    all_logits = []
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        total_loss += criterion(logits, yb).item() * xb.size(0)
        preds = (torch.sigmoid(logits) >= 0.5).float()
        correct += (preds == yb).sum().item()
        n += xb.size(0)
        all_logits.append(logits.cpu())
    return total_loss / n, correct / n, torch.cat(all_logits)


history = {"train_loss": [], "val_loss": [], "val_acc": []}
best_val_loss = float("inf")
best_state = None
best_epoch = 0
epochs_no_improve = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss, seen = 0.0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)

        optimizer.zero_grad()            # 1. reset gradients
        logits = model(xb)               # 2. forward
        loss = criterion(logits, yb)     # 3. loss
        loss.backward()                  # 4. backward
        optimizer.step()                 # 5. update weights

        running_loss += loss.item() * xb.size(0)
        seen += xb.size(0)

    train_loss = running_loss / seen
    val_loss, val_acc, _ = evaluate(model, val_loader)
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    print(f"Epoch {epoch:02d}/{EPOCHS} | train_loss {train_loss:.4f} | "
          f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f}")

    # Early stopping on validation loss (keeps the best weights)
    if val_loss < best_val_loss - 1e-4:
        best_val_loss = val_loss
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = epoch
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch} "
                  f"(no val_loss improvement for {PATIENCE} epochs).")
            break

model.load_state_dict(best_state)
print(f"Restored best weights from epoch {best_epoch} (val_loss {best_val_loss:.4f})")

torch.save(model.state_dict(), MODEL_PATH)
print(f"Saved state_dict to {MODEL_PATH}")

_, acc_original, logits_original = evaluate(model, val_loader)

loaded_model = MLP(n_features).to(DEVICE)
loaded_model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
loaded_model.eval()                       # disables Dropout, BatchNorm uses running stats

_, acc_loaded, logits_loaded = evaluate(loaded_model, val_loader)

print(f"Original model val accuracy: {acc_original:.4f}")
print(f"Loaded   model val accuracy: {acc_loaded:.4f}")
assert acc_original == acc_loaded, "Accuracies differ!"
assert torch.equal(logits_original, logits_loaded), "Logits differ!"
print("Verified: accuracy and every output logit are identical after reload.")

X_train = scaler.transform(train_df[feature_cols])
X_val = scaler.transform(val_df[feature_cols])
y_train, y_val = train_df[TARGET_COL].values, val_df[TARGET_COL].values

logreg = LogisticRegression(max_iter=1000, random_state=SEED)
logreg.fit(X_train, y_train)
acc_logreg = accuracy_score(y_val, logreg.predict(X_val))

print("\n=== Comparison on validation set ===")
print(f"PyTorch MLP          : {acc_loaded:.4f}")
print(f"Logistic Regression  : {acc_logreg:.4f}")
diff = acc_loaded - acc_logreg
print(f"Difference (MLP - LR): {diff:+.4f}")


try:
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(history["train_loss"], label="train loss")
    ax1.plot(history["val_loss"], label="val loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax2 = ax1.twinx()
    ax2.plot(history["val_acc"], color="green", label="val acc")
    ax2.set_ylabel("accuracy")
    fig.legend(loc="center right")
    fig.tight_layout()
    fig.savefig("training_curves.png", dpi=120)
    print("Saved training_curves.png")
except ImportError:
    pass
