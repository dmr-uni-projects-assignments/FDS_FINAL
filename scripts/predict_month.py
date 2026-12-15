import argparse
import json
import os
import sys
from typing import Any
import numpy as np
import pandas as pd

BASE_DATE_DEFAULT = "2015-01-01"
DAYS_PER_MONTH_DEFAULT = 365.25 / 12.0


def parse_months(args: argparse.Namespace) -> np.ndarray:
    values: list[float] = []
    if args.months:
        for raw in args.months:
            for token in str(raw).split(","):
                token = token.strip()
                if token:
                    values.append(float(token))

    if args.range:
        start_m, stop_m, step_m = args.range
        if step_m <= 0:
            raise ValueError("--range step must be > 0")
        grid = np.arange(start_m, stop_m + (step_m * 0.5), step_m, dtype=float)
        values.extend(grid.tolist())

    if not values:
        raise ValueError("Provide at least one month via --months or --range")

    return np.asarray(sorted(set(values)), dtype=float)


def predict_naive(cfg: dict[str, Any], months: np.ndarray) -> np.ndarray:
    sub = cfg.get("naive", {})
    last_val = float(sub.get("last_value", cfg.get("last_train_value", 0.0)))
    return np.full(len(months), last_val, dtype=float)


def predict_linear(cfg: dict[str, Any], months: np.ndarray) -> np.ndarray:
    sub = cfg.get("linear_regression", {})
    slope = float(sub["slope"])
    intercept = float(sub["intercept"])
    return intercept + slope * months


def predict_statsmodels_series(
    model_dir: str,
    cfg: dict[str, Any],
    sub_cfg: dict[str, Any],
    months: np.ndarray,
) -> np.ndarray:
    from statsmodels.tsa.statespace.sarimax import SARIMAXResults

    artifact_name = sub_cfg.get("artifact", "sarimax_model.pkl")
    artifact_path = os.path.join(model_dir, artifact_name)
    res = SARIMAXResults.load(artifact_path)

    anchor_month = float(cfg.get("last_train_month", 119.0))
    step_size = float(cfg.get("step_size", 1.0))

    max_rel = max((m - anchor_month) / max(step_size, 1e-6) for m in months)
    max_steps = max(1, int(np.ceil(max_rel)) + 1)
    fcst = np.asarray(res.forecast(steps=max_steps), dtype=float)

    # Also allow looking up already-observed historical y values for months <= max(history_m)
    hist_m = np.asarray(cfg.get("history_m", []), dtype=float)
    hist_y = np.asarray(cfg.get("history_y", []), dtype=float)
    hist_lookup = {}
    if len(hist_m) == len(hist_y) and len(hist_m) > 0:
        for hm, hy in zip(hist_m, hist_y):
            hist_lookup[float(hm)] = float(hy)

    preds = np.empty_like(months, dtype=float)
    for idx, m in enumerate(months):
        m_f = float(m)
        rel_step = (m_f - anchor_month) / max(step_size, 1e-6)
        step_idx = int(round(rel_step)) - 1
        if 0 <= step_idx < len(fcst):
            preds[idx] = fcst[step_idx]
        elif m_f in hist_lookup:
            preds[idx] = hist_lookup[m_f]
        elif step_idx < 0:
            preds[idx] = float(cfg.get("last_train_value", fcst[0]))
        else:
            preds[idx] = float(fcst[-1])
    return preds


def predict_prophet(model_dir: str, cfg: dict[str, Any], months: np.ndarray) -> np.ndarray:
    from prophet.serialize import model_from_json

    model_path = os.path.join(model_dir, cfg.get("artifact", "prophet_model.json"))
    with open(model_path, "r", encoding="utf-8") as f:
        model = model_from_json(f.read())

    base_ts = pd.Timestamp(cfg.get("base_date", BASE_DATE_DEFAULT))
    days_per_month = float(cfg.get("days_per_month", DAYS_PER_MONTH_DEFAULT))
    ds = base_ts + pd.to_timedelta(months * days_per_month, unit="D")
    fcst = model.predict(pd.DataFrame({"ds": ds}))
    return fcst["yhat"].to_numpy(dtype=float)


def predict_xgboost(model_dir: str, cfg: dict[str, Any], months: np.ndarray) -> np.ndarray:
    import xgboost as xgb

    booster = xgb.XGBRegressor()
    booster.load_model(os.path.join(model_dir, cfg.get("artifact", "xgb_model.json")))

    feature_cols: list[str] = cfg["feature_cols"]
    hist_y: list[float] = [float(v) for v in cfg.get("history_y", [])]
    last_val = hist_y[-1] if hist_y else 0.0

    preds = np.empty_like(months, dtype=float)
    rolling_y = list(hist_y)

    for idx, m in enumerate(months):
        y_arr = np.asarray(rolling_y, dtype=float)

        def get_lag(k: int) -> float:
            if len(y_arr) >= k:
                return float(y_arr[-k])
            return float(y_arr[0]) if len(y_arr) > 0 else last_val

        def roll_mean(w: int) -> float:
            if len(y_arr) == 0:
                return last_val
            return float(np.mean(y_arr[-min(w, len(y_arr)) :]))

        def roll_std(w: int) -> float:
            if len(y_arr) <= 1:
                return 0.0
            return float(np.std(y_arr[-min(w, len(y_arr)) :]))

        row_map = {
            "month_x": float(m),
            "sin_12": float(np.sin(2.0 * np.pi * m / 12.0)),
            "cos_12": float(np.cos(2.0 * np.pi * m / 12.0)),
            "month_mod_12": float(np.mod(m, 12.0)),
            "lag_1": get_lag(1),
            "lag_2": get_lag(2),
            "lag_3": get_lag(3),
            "lag_6": get_lag(6),
            "lag_12": get_lag(12),
            "roll_mean_3": roll_mean(3),
            "roll_mean_6": roll_mean(6),
            "roll_mean_12": roll_mean(12),
            "roll_std_6": roll_std(6),
        }
        x_row = pd.DataFrame([{c: row_map[c] for c in feature_cols}])
        yhat = float(booster.predict(x_row)[0])
        preds[idx] = yhat
        rolling_y.append(yhat)

    return preds


def predict_lstm(model_dir: str, cfg: dict[str, Any], months: np.ndarray) -> np.ndarray:
    import torch
    import torch.nn as nn

    lookback = int(cfg.get("lookback", 12))
    hidden_size = int(cfg.get("hidden_size", 16))
    input_size = int(cfg.get("input_size", 4))
    y_mean = float(cfg["y_mean"])
    y_std = float(cfg["y_std"]) or 1.0

    hist_m = np.asarray(cfg.get("history_m", []), dtype=np.float32)
    hist_y_scaled = ((np.asarray(cfg.get("history_y", []), dtype=np.float32) - y_mean) / y_std).tolist()
    hist_m_list = hist_m.tolist()

    class GenderLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=1, batch_first=True)
            self.dropout = nn.Dropout(0.2)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.lstm(x)
            return self.fc(self.dropout(out[:, -1, :])).squeeze(-1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GenderLSTM().to(device)
    state_dict = torch.load(os.path.join(model_dir, cfg.get("artifact", "lstm_weights.pt")), map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    preds = np.empty_like(months, dtype=float)
    cur_m = list(hist_m_list)
    cur_y_s = list(hist_y_scaled)

    with torch.no_grad():
        for idx, m in enumerate(months):
            m_arr = np.asarray(cur_m[-lookback:], dtype=np.float32)
            y_arr = np.asarray(cur_y_s[-lookback:], dtype=np.float32)

            if len(m_arr) == 0:
                m_arr = np.array([float(m)], dtype=np.float32)
                y_arr = np.array([0.0], dtype=np.float32)

            dt = (float(m) - m_arr) / 12.0
            sin_p = np.sin(2.0 * np.pi * m_arr / 12.0)
            cos_p = np.cos(2.0 * np.pi * m_arr / 12.0)
            seq = np.column_stack([y_arr, dt, sin_p, cos_p]).astype(np.float32)

            if len(seq) < lookback:
                pad = np.zeros((lookback - len(seq), seq.shape[1]), dtype=np.float32)
                seq = np.vstack([pad, seq])

            x_t = torch.from_numpy(seq).unsqueeze(0).to(device)
            y_hat_s = float(model(x_t).cpu().numpy()[0])
            y_hat = y_hat_s * y_std + y_mean
            preds[idx] = y_hat

            cur_m.append(float(m))
            cur_y_s.append(y_hat_s)

    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict target values for arbitrary month x-coordinates.")
    parser.add_argument("model_dir", help="Path to saved model config directory")
    parser.add_argument(
        "--model",
        default="all",
        help="For baselines config: naive, linear_regression, arima, sarima, or all (default: all)",
    )
    parser.add_argument("--months", nargs="*", help="Explicit month x-coordinates (e.g. 144 144.5 150)")
    parser.add_argument("--range", nargs=3, type=float, metavar=("START", "STOP", "STEP"), help="Range of month x-coordinates")
    parser.add_argument("--out-csv", help="Optional output CSV path")
    args = parser.parse_args()

    cfg_path = os.path.join(args.model_dir, "config.json")
    if not os.path.exists(cfg_path):
        print(f"config.json not found in {args.model_dir}")
        sys.exit(1)

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    try:
        months = parse_months(args)
    except ValueError as exc:
        print(f"error: {exc}")
        sys.exit(1)

    target_col = cfg.get("target_col", "target")
    out_df = pd.DataFrame({"month": months})

    if cfg.get("model_family") == "baselines":
        chosen = args.model.lower().strip()
        available = ["naive", "linear_regression", "arima", "sarima"]
        targets = available if chosen == "all" else [chosen]

        for name in targets:
            if name == "naive":
                out_df[f"{target_col}_naive"] = np.round(predict_naive(cfg, months), 6)
            elif name == "linear_regression":
                out_df[f"{target_col}_linear_regression"] = np.round(predict_linear(cfg, months), 6)
            elif name in ("arima", "sarima"):
                sub = cfg.get(name, {})
                out_df[f"{target_col}_{name}"] = np.round(
                    predict_statsmodels_series(args.model_dir, cfg, sub, months), 6
                )
            else:
                print(f"unknown baseline model: {name} (choose from {available} or all)")
                sys.exit(1)
    else:
        model_type = cfg.get("model_type", "").lower()
        if model_type == "prophet":
            preds = predict_prophet(args.model_dir, cfg, months)
        elif model_type == "xgboost":
            preds = predict_xgboost(args.model_dir, cfg, months)
        elif model_type == "lstm":
            preds = predict_lstm(args.model_dir, cfg, months)
        else:
            print(f"unsupported model config: {cfg_path}")
            sys.exit(1)
        out_df[f"predicted_{target_col}"] = np.round(preds, 6)

    print(out_df.to_string(index=False))

    if args.out_csv:
        out_dir = os.path.dirname(args.out_csv)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        out_df.to_csv(args.out_csv, index=False)
        print(f"saved predictions -> {args.out_csv}")


if __name__ == "__main__":
    main()