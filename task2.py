"""Task 2: a small, reproducible PyTorch training pipeline."""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from pathlib import Path

# Keep the bundled Windows Python DLL directory visible to PyTorch's native extension.
_python_dll_dir = os.add_dll_directory(sys.base_prefix) if os.name == "nt" else None

import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset


SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "breast_cancer.csv"


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_csv_if_missing(path: Path = DATA_PATH) -> None:
    """Materialize sklearn's bundled dataset so CsvDataset reads an actual CSV."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset = load_breast_cancer()
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([*dataset.feature_names, "target"])
        writer.writerows(np.column_stack((dataset.data, dataset.target)))


class CsvDataset(Dataset):
    """Read selected rows from a CSV and standardize features with train stats."""

    def __init__(self, csv_path: Path, indices: np.ndarray, mean: np.ndarray, scale: np.ndarray):
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "target" not in reader.fieldnames:
                raise ValueError("CSV must contain feature columns and a 'target' column")
            self.feature_names = [name for name in reader.fieldnames if name != "target"]
            rows = list(reader)

        all_features = np.asarray(
            [[float(row[name]) for name in self.feature_names] for row in rows], dtype=np.float32
        )
        all_labels = np.asarray([float(row["target"]) for row in rows], dtype=np.float32)
        self.features = ((all_features[indices] - mean) / scale).astype(np.float32)
        self.labels = all_labels[indices].reshape(-1, 1).astype(np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.features[index]), torch.from_numpy(self.labels[index])


class MLP(nn.Module):
    """30 -> 48 -> 48 -> 1 binary classifier (4,081 parameters)."""

    def __init__(self, input_features: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_features, 48),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(48, 48),
            nn.BatchNorm1d(48),
            nn.ReLU(),
            nn.Dropout(p=0.25),
            nn.Linear(48, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, torch.Tensor]:
    model.eval()
    predictions, labels = [], []
    with torch.no_grad():
        for features, targets in loader:
            logits = model(features.to(device))
            predictions.append(torch.sigmoid(logits).cpu())
            labels.append(targets)
    probabilities = torch.cat(predictions)
    targets = torch.cat(labels)
    accuracy = float(((probabilities >= 0.5) == targets.bool()).float().mean().item())
    return accuracy, probabilities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Breast-cancer CSV path")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()

    seed_everything()
    make_csv_if_missing(args.data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with args.data.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "target" not in reader.fieldnames:
            raise ValueError("CSV must contain feature columns and a 'target' column")
        feature_names = [name for name in reader.fieldnames if name != "target"]
        records = list(reader)
    features = np.asarray([[float(row[name]) for name in feature_names] for row in records], dtype=np.float32)
    labels = np.asarray([int(float(row["target"])) for row in records], dtype=np.int64)
    indices = np.arange(len(labels))
    train_indices, val_indices = train_test_split(
        indices, test_size=0.2, stratify=labels, random_state=SEED
    )

    # Fit scaling statistics only on the training partition to avoid leakage.
    mean = features[train_indices].mean(axis=0)
    scale = features[train_indices].std(axis=0)
    scale[scale == 0.0] = 1.0
    train_dataset = CsvDataset(args.data, train_indices, mean, scale)
    val_dataset = CsvDataset(args.data, val_indices, mean, scale)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    model = MLP(input_features=len(feature_names)).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"Params: {parameter_count:,}")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_accuracy = -1.0
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_labels)
            total_examples += len(batch_labels)

        train_loss = total_loss / total_examples
        val_accuracy, _ = evaluate(model, val_loader, device)
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | val_accuracy={val_accuracy:.4f}")

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after epoch {epoch} (patience={args.patience}).")
                break

    assert best_state is not None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "best_model_state.pt"
    torch.save(best_state, checkpoint_path)

    model.load_state_dict(best_state)
    model.eval()
    best_accuracy_check, val_probabilities = evaluate(model, val_loader, device)
    print(f"Best val accuracy {best_accuracy:.2f} at epoch {best_epoch}")

    reloaded_model = MLP(input_features=len(feature_names)).to(device)
    reloaded_state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    reloaded_model.load_state_dict(reloaded_state)
    reloaded_model.eval()
    reloaded_accuracy, reloaded_probabilities = evaluate(reloaded_model, val_loader, device)
    identical_predictions = torch.equal(val_probabilities, reloaded_probabilities)
    identical_accuracy = reloaded_accuracy == best_accuracy_check
    print(f"Reloaded model accuracy: {reloaded_accuracy:.2f} (identical={identical_predictions and identical_accuracy})")

    # Compare against sklearn with the same split and training-only scaling.
    x_train = ((features[train_indices] - mean) / scale)
    x_val = ((features[val_indices] - mean) / scale)
    baseline = LogisticRegression(max_iter=2000, random_state=SEED)
    baseline.fit(x_train, labels[train_indices])
    baseline_accuracy = float(baseline.score(x_val, labels[val_indices]))
    print(f"Scikit-learn logistic regression val accuracy: {baseline_accuracy:.2f}")
    print(f"Saved state_dict: {checkpoint_path}")

    if not (identical_predictions and identical_accuracy):
        raise RuntimeError("Reloaded model predictions did not exactly match the saved model")


if __name__ == "__main__":
    main()
