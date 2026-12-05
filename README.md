# Task 2 — PyTorch Training Pipeline

This project trains a binary classifier on scikit-learn's Wisconsin breast-cancer dataset. The dataset is stored as CSV and loaded through `CsvDataset`. Features are standardized using training-partition statistics only. The MLP uses two 48-unit BatchNorm/ReLU/Dropout blocks; that gives 4,081 trainable parameters, close to the requested 4,000.

## Run

```bash
python -m pip install -r requirements.txt
python task2.py
```

The script trains for up to 40 epochs, saves the best `state_dict` under `outputs/`, reloads it into a fresh model, and checks that validation probabilities and accuracy are identical. It also reports the validation accuracy of scikit-learn logistic regression on the same split.

The dataset CSV is included so the run does not need to download data. If it is missing, `task2.py` recreates it from scikit-learn's bundled breast-cancer dataset.

## Demonstrated run

With the fixed seed, the run printed `Params: 4,081`, selected `Best val accuracy 0.98 at epoch 14`, stopped after epoch 22, and reported `Reloaded model accuracy: 0.98 (identical=True)`. The logistic-regression baseline scored 0.98 on the same validation split.
