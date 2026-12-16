import json
import os
import random
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

EXP_START_MONTH = 120.0
EXP_VAL_SPLIT = 138.0
LOOKBACK = 6
HIDDEN_SIZE = 8
EPOCHS = 150
BATCH_SIZE = 8
LR = 1e-3


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_sequences(
    months: np.ndarray,
    values: np.ndarray,
    y_mean: float,
    y_std: float,
    start_idx_min: int = 1,
    lookback: int = LOOKBACK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[float] = []
    ms: list[float] = []

    for i in range(start_idx_min, len(months)):
        start = max(0, i - lookback)
        hist_m = months[start:i]
        hist_y = (values[start:i] - y_mean) / y_std

        dt = (months[i] - hist_m) / 12.0
        sin_p = np.sin(2.0 * np.pi * hist_m / 12.0)
        cos_p = np.cos(2.0 * np.pi * hist_m / 12.0)

        seq = np.column_stack([hist_y, dt, sin_p, cos_p]).astype(np.float32)
        if len(seq) < lookback:
            pad = np.zeros((lookback - len(seq), seq.shape[1]), dtype=np.float32)
            seq = np.vstack([pad, seq])

        xs.append(seq)
        ys.append(float((values[i] - y_mean) / y_std))
        ms.append(float(months[i]))

    if not xs:
        return (
            np.empty((0, lookback, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float64),
        )
    return np.stack(xs), np.array(ys, dtype=np.float32), np.array(ms, dtype=np.float64)


class ExpGenderLSTM(nn.Module):
    def __init__(self, input_size: int = 4, hidden_size: int = HIDDEN_SIZE) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.15)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(self.dropout(out[:, -1, :])).squeeze(-1)


def fit_lstm(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    device: torch.device,
    epochs: int = EPOCHS,
) -> ExpGenderLSTM:
    model = ExpGenderLSTM(input_size=x_tr.shape[-1], hidden_size=HIDDEN_SIZE).to(device)
    ds = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr))
    loader = DataLoader(ds, batch_size=min(BATCH_SIZE, len(ds)), shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-3)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = loss_fn(pred, by)
            loss.backward()
            optimizer.step()
    return model


def main() -> None:
    if len(sys.argv) < 5:
        print("Usage: python train_exp_lstm.py <data.csv> <month_col> <target_col> <config_dir>")
        sys.exit(1)

    csv_path, month_col, target_col, config_dir = sys.argv[1:5]
    df = pd.read_csv(csv_path)
    if month_col not in df.columns or target_col not in df.columns:
        print(f"missing columns: {month_col} or {target_col}")
        sys.exit(1)

    df[month_col] = pd.to_numeric(df[month_col], errors="coerce")
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    exp_df = (
        df[df[month_col] >= EXP_START_MONTH]
        .dropna(subset=[month_col, target_col])
        .sort_values(month_col)
        .reset_index(drop=True)
    )

    if len(exp_df) < 5:
        print(f"not enough experimental rows (month >= {EXP_START_MONTH}): found {len(exp_df)}")
        sys.exit(1)

    months = exp_df[month_col].to_numpy(dtype=np.float64)
    values = exp_df[target_col].to_numpy(dtype=np.float64)

    y_mean = float(np.mean(values))
    y_std = float(np.std(values))
    if y_std < 1e-8:
        y_std = 1.0

    x_all, y_all, m_all = build_sequences(months, values, y_mean, y_std, start_idx_min=1)
    if len(x_all) < 3:
        print("not enough sequence samples for experimental LSTM")
        sys.exit(1)

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_mask = m_all < EXP_VAL_SPLIT
    te_mask = m_all >= EXP_VAL_SPLIT
    if np.sum(tr_mask) >= 2 and np.sum(te_mask) >= 1:
        eval_m = fit_lstm(x_all[tr_mask], y_all[tr_mask], device=device)
        eval_m.eval()
        with torch.no_grad():
            pred_s = eval_m(torch.from_numpy(x_all[te_mask]).to(device)).cpu().numpy()
        y_te_actual = y_all[te_mask] * y_std + y_mean
        pred_actual = pred_s * y_std + y_mean
        mae = float(mean_absolute_error(y_te_actual, pred_actual))
        rmse = float(root_mean_squared_error(y_te_actual, pred_actual))
    else:
        mae, rmse = 0.0, 0.0

    set_seed(42)
    full_m = fit_lstm(x_all, y_all, device=device)

    os.makedirs(config_dir, exist_ok=True)
    weights_path = os.path.join(config_dir, "lstm_weights.pt")
    torch.save(full_m.state_dict(), weights_path)

    cfg = {
        "model_type": "lstm",
        "experiment_regime": "post_ai_month_gte_120",
        "month_col": month_col,
        "target_col": target_col,
        "exp_start_month": EXP_START_MONTH,
        "lookback": LOOKBACK,
        "hidden_size": HIDDEN_SIZE,
        "input_size": int(x_all.shape[-1]),
        "y_mean": y_mean,
        "y_std": y_std,
        "history_m": [float(v) for v in months.tolist()],
        "history_y": [float(v) for v in values.tolist()],
        "artifact": "lstm_weights.pt",
        "mae": mae,
        "rmse": rmse,
    }
    cfg_path = os.path.join(config_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(f"[EXP LSTM] device={device} | target={target_col} | seqs={len(x_all)} | MAE={mae:.6f}, RMSE={rmse:.6f}")


if __name__ == "__main__":
    main()