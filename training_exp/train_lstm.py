import json
import os
import random
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

LOOKBACK = 12
HIDDEN_SIZE = 16
EPOCHS = 120
BATCH_SIZE = 16
LR = 1e-3


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else float("nan")

    if len(y_true) >= 2 and np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12:
        r = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        r = 0.0

    nonzero_mask = np.abs(y_true) > 1e-12
    mape = (
        float(np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])) * 100.0)
        if np.any(nonzero_mask)
        else float("nan")
    )

    dir_acc = (
        float(np.mean(np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred))) * 100.0)
        if len(y_true) >= 2
        else float("nan")
    )
    max_err = float(np.max(np.abs(y_true - y_pred)))
    bias = float(np.mean(y_pred - y_true))

    return {
        "mae": mae,
        "rmse": rmse,
        "r": r,
        "r2": r2,
        "mape_pct": mape,
        "dir_acc_pct": dir_acc,
        "max_err": max_err,
        "bias": bias,
    }


def build_sequences(
    months: np.ndarray,
    values: np.ndarray,
    y_mean: float,
    y_std: float,
    predicate,
    lookback: int = LOOKBACK,
) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[float] = []

    for i in range(len(months)):
        if not predicate(months[i]):
            continue
        start = max(0, i - lookback)
        if start == i:
            continue

        hist_m = months[start:i]
        hist_y = (values[start:i] - y_mean) / y_std

        dt = (months[i] - hist_m) / 12.0
        sin_p = np.sin(2.0 * np.pi * hist_m / 12.0)
        cos_p = np.cos(2.0 * np.pi * hist_m / 12.0)

        seq = np.column_stack([hist_y, dt, sin_p, cos_p])
        if len(seq) < lookback:
            pad_len = lookback - len(seq)
            pad = np.zeros((pad_len, seq.shape[1]), dtype=np.float32)
            seq = np.vstack([pad, seq])

        xs.append(seq.astype(np.float32))
        ys.append(float((values[i] - y_mean) / y_std))

    if not xs:
        return np.empty((0, lookback, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)
    return np.stack(xs), np.array(ys, dtype=np.float32)


class GenderLSTM(nn.Module):
    def __init__(self, input_size: int = 4, hidden_size: int = HIDDEN_SIZE) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_step = out[:, -1, :]
        return self.fc(self.dropout(last_step)).squeeze(-1)


def main() -> None:
    if len(sys.argv) < 5:
        print("Usage: python train_lstm.py <data.csv> <month_col> <target_col> <config_dir>")
        sys.exit(1)

    csv_path = sys.argv[1]
    month_col = sys.argv[2]
    target_col = sys.argv[3]
    config_dir = sys.argv[4]

    df = pd.read_csv(csv_path)
    if month_col not in df.columns or target_col not in df.columns:
        print(f"missing columns: {month_col} or {target_col}")
        sys.exit(1)

    df[month_col] = pd.to_numeric(df[month_col], errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[month_col, target_col]).sort_values(month_col).reset_index(drop=True)

    months = df[month_col].to_numpy(dtype=np.float64)
    values = df[target_col].to_numpy(dtype=np.float64)

    train_mask = months < 120.0
    test_mask = months >= 120.0
    if not np.any(train_mask) or not np.any(test_mask):
        print(f"split produced empty set (train={np.sum(train_mask)}, test={np.sum(test_mask)})")
        sys.exit(1)

    train_vals = values[train_mask]
    y_mean = float(np.mean(train_vals))
    y_std = float(np.std(train_vals))
    if y_std < 1e-8:
        y_std = 1.0

    x_train, y_train = build_sequences(months, values, y_mean, y_std, lambda m: m < 120.0)
    x_test, y_test_scaled = build_sequences(months, values, y_mean, y_std, lambda m: m >= 120.0)
    y_test = y_test_scaled * y_std + y_mean

    if len(x_train) == 0 or len(x_test) == 0:
        print("not enough sequence samples to train/evaluate")
        sys.exit(1)

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    model = GenderLSTM(input_size=x_train.shape[-1], hidden_size=HIDDEN_SIZE).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(EPOCHS):
        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        test_tensor = torch.from_numpy(x_test).to(device)
        pred_scaled = model(test_tensor).cpu().numpy()
        preds = pred_scaled * y_std + y_mean

    m = compute_metrics(y_test, preds)

    print(
        f"device={device} | target={target_col} | train seqs={len(x_train)} | test seqs={len(x_test)}"
    )
    print(
        f"LSTM -> MAE: {m['mae']:.6f} | RMSE: {m['rmse']:.6f} | "
        f"R: {m['r']:.6f} | R^2: {m['r2']:.6f} | "
        f"MAPE: {m['mape_pct']:.2f}% | DirAcc: {m['dir_acc_pct']:.1f}% | "
        f"MaxErr: {m['max_err']:.6f} | Bias: {m['bias']:+.6f}"
    )

    os.makedirs(config_dir, exist_ok=True)
    weights_path = os.path.join(config_dir, "lstm_weights.pt")
    torch.save(model.state_dict(), weights_path)

    cfg = {
        "model_type": "lstm",
        "month_col": month_col,
        "target_col": target_col,
        "split_threshold": 120.0,
        "lookback": LOOKBACK,
        "hidden_size": HIDDEN_SIZE,
        "input_size": int(x_train.shape[-1]),
        "y_mean": y_mean,
        "y_std": y_std,
        "history_m": [float(v) for v in months.tolist()],
        "history_y": [float(v) for v in values.tolist()],
        "artifact": "lstm_weights.pt",
        **m,
    }
    cfg_path = os.path.join(config_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"saved lstm config -> {cfg_path}")


if __name__ == "__main__":
    main()