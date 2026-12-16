import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

CSV_PATH = os.path.join(PROJECT_ROOT, "training.csv")
CONFIGS_MAIN_DIR = os.path.join(PROJECT_ROOT, "configs", "main")
OUT_IMG = os.path.join(SCRIPT_DIR, "gender_forecasts_all_months.png")

BASE_DATE_DEFAULT = "2015-01-01"
DAYS_PER_MONTH_DEFAULT = 365.25 / 12.0
SHARED_YLIM = (-0.75, -0.10)


def load_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_baselines_all_months(model_dir: str, months: np.ndarray) -> dict[str, np.ndarray]:
    from statsmodels.tsa.statespace.sarimax import SARIMAXResults

    cfg = load_json(os.path.join(model_dir, "config.json"))
    out: dict[str, np.ndarray] = {}

    # Naive
    last_val = float(cfg.get("naive", {}).get("last_value", cfg.get("last_train_value", 0.0)))
    out["Naive"] = np.full(len(months), last_val, dtype=float)

    # Linear Regression
    lr_cfg = cfg["linear_regression"]
    out["Linear Regression"] = float(lr_cfg["intercept"]) + float(lr_cfg["slope"]) * months

    # ARIMA & SARIMA (in-sample predictions + out-of-sample forecast)
    anchor_month = float(cfg.get("last_train_month", 119.0))
    hist_m = np.asarray(cfg.get("history_m", months), dtype=float)
    hist_y = np.asarray(cfg.get("history_y", []), dtype=float)
    hist_lookup = {float(m): float(y) for m, y in zip(hist_m, hist_y)}

    for label, key, default_file in [
        ("ARIMA", "arima", "arima_model.pkl"),
        ("SARIMA", "sarima", "sarima_model.pkl"),
    ]:
        sub = cfg.get(key, {})
        res = SARIMAXResults.load(os.path.join(model_dir, sub.get("artifact", default_file)))
        n_train = len(res.data.endog)

        in_sample = np.asarray(res.predict(start=0, end=n_train - 1), dtype=float)

        max_rel = max(((float(m) - anchor_month) for m in months), default=0.0)
        n_ahead = max(1, int(np.ceil(max_rel)) + 2)
        fcst = np.asarray(res.forecast(steps=n_ahead), dtype=float)

        preds = np.empty(len(months), dtype=float)
        for i, m in enumerate(months):
            m_f = float(m)
            rel_idx = int(round(m_f - hist_m[0])) if len(hist_m) > 0 else int(round(m_f))
            if m_f <= anchor_month and 0 <= rel_idx < len(in_sample):
                preds[i] = in_sample[rel_idx]
            elif m_f > anchor_month:
                step_idx = int(round(m_f - anchor_month)) - 1
                if 0 <= step_idx < len(fcst):
                    preds[i] = fcst[step_idx]
                else:
                    preds[i] = float(fcst[-1])
            elif m_f in hist_lookup:
                preds[i] = hist_lookup[m_f]
            else:
                preds[i] = float(in_sample[max(0, min(rel_idx, len(in_sample) - 1))])
        out[label] = preds

    return out


def predict_prophet_all_months(model_dir: str, months: np.ndarray) -> np.ndarray:
    from prophet.serialize import model_from_json

    cfg = load_json(os.path.join(model_dir, "config.json"))
    with open(os.path.join(model_dir, cfg.get("artifact", "prophet_model.json")), "r", encoding="utf-8") as f:
        model = model_from_json(f.read())

    base_ts = pd.Timestamp(cfg.get("base_date", BASE_DATE_DEFAULT))
    days_per_month = float(cfg.get("days_per_month", DAYS_PER_MONTH_DEFAULT))
    ds = base_ts + pd.to_timedelta(months * days_per_month, unit="D")
    fcst = model.predict(pd.DataFrame({"ds": ds}))
    return fcst["yhat"].to_numpy(dtype=float)


def predict_xgboost_all_months(model_dir: str, months: np.ndarray, actual_y: np.ndarray) -> np.ndarray:
    import xgboost as xgb

    cfg = load_json(os.path.join(model_dir, "config.json"))
    booster = xgb.XGBRegressor()
    booster.load_model(os.path.join(model_dir, cfg.get("artifact", "xgb_model.json")))

    feature_cols: list[str] = cfg["feature_cols"]
    hist_m = [float(v) for v in cfg.get("history_m", months.tolist())]
    hist_y = [float(v) for v in cfg.get("history_y", actual_y.tolist())]
    hist_lookup = {m: y for m, y in zip(hist_m, hist_y)}

    preds = np.empty(len(months), dtype=float)
    rolling_y: list[float] = []

    for i, m in enumerate(months):
        m_f = float(m)
        y_arr = np.asarray(rolling_y, dtype=float)
        fallback = float(actual_y[i]) if i < len(actual_y) else (float(y_arr[-1]) if len(y_arr) > 0 else 0.0)

        def get_lag(k: int) -> float:
            if len(y_arr) >= k:
                return float(y_arr[-k])
            return float(y_arr[0]) if len(y_arr) > 0 else fallback

        def roll_mean(w: int) -> float:
            if len(y_arr) == 0:
                return fallback
            return float(np.mean(y_arr[-min(w, len(y_arr)) :]))

        def roll_std(w: int) -> float:
            if len(y_arr) <= 1:
                return 0.0
            return float(np.std(y_arr[-min(w, len(y_arr)) :]))

        row_map = {
            "month_x": m_f,
            "sin_12": float(np.sin(2.0 * np.pi * m_f / 12.0)),
            "cos_12": float(np.cos(2.0 * np.pi * m_f / 12.0)),
            "month_mod_12": float(np.mod(m_f, 12.0)),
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
        preds[i] = yhat

        rolling_y.append(hist_lookup.get(m_f, yhat))

    return preds


def predict_lstm_all_months(model_dir: str, months: np.ndarray, actual_y: np.ndarray) -> np.ndarray:
    import torch
    import torch.nn as nn

    cfg = load_json(os.path.join(model_dir, "config.json"))
    lookback = int(cfg.get("lookback", 12))
    hidden_size = int(cfg.get("hidden_size", 16))
    input_size = int(cfg.get("input_size", 4))
    y_mean = float(cfg["y_mean"])
    y_std = float(cfg["y_std"]) or 1.0

    hist_m = [float(v) for v in cfg.get("history_m", [])]
    hist_y = [float(v) for v in cfg.get("history_y", [])]
    hist_lookup = {m: y for m, y in zip(hist_m, hist_y)}

    class GenderLSTM(nn.Module):
        def __init__(self) -> None:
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
            return self.fc(self.dropout(out[:, -1, :])).squeeze(-1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GenderLSTM().to(device)
    state_dict = torch.load(
        os.path.join(model_dir, cfg.get("artifact", "lstm_weights.pt")),
        map_location=device,
    )
    model.load_state_dict(state_dict)
    model.eval()

    preds = np.empty(len(months), dtype=float)
    cur_m: list[float] = []
    cur_y_s: list[float] = []

    with torch.no_grad():
        for i, m in enumerate(months):
            m_f = float(m)
            m_arr = np.asarray(cur_m[-lookback:], dtype=np.float32)
            y_arr = np.asarray(cur_y_s[-lookback:], dtype=np.float32)

            if len(m_arr) == 0:
                m_arr = np.array([m_f], dtype=np.float32)
                y_arr = np.array([0.0], dtype=np.float32)

            dt = (m_f - m_arr) / 12.0
            sin_p = np.sin(2.0 * np.pi * m_arr / 12.0)
            cos_p = np.cos(2.0 * np.pi * m_arr / 12.0)
            seq = np.column_stack([y_arr, dt, sin_p, cos_p]).astype(np.float32)

            if len(seq) < lookback:
                pad = np.zeros((lookback - len(seq), seq.shape[1]), dtype=np.float32)
                seq = np.vstack([pad, seq])

            x_t = torch.from_numpy(seq).unsqueeze(0).to(device)
            y_hat_s = float(model(x_t).cpu().numpy()[0])
            y_hat = y_hat_s * y_std + y_mean
            preds[i] = y_hat

            cur_m.append(m_f)
            obs_y = hist_lookup.get(m_f, actual_y[i] if i < len(actual_y) else y_hat)
            cur_y_s.append((float(obs_y) - y_mean) / y_std)

    return preds


def collect_all_predictions(target_col: str, months: np.ndarray, actual_y: np.ndarray) -> dict[str, np.ndarray]:
    preds: dict[str, np.ndarray] = {}

    base_dir = os.path.join(CONFIGS_MAIN_DIR, f"baselines_{target_col}")
    if os.path.exists(os.path.join(base_dir, "config.json")):
        preds.update(predict_baselines_all_months(base_dir, months))

    prophet_dir = os.path.join(CONFIGS_MAIN_DIR, f"prophet_{target_col}")
    if os.path.exists(os.path.join(prophet_dir, "config.json")):
        preds["Prophet"] = predict_prophet_all_months(prophet_dir, months)

    xgb_dir = os.path.join(CONFIGS_MAIN_DIR, f"xgboost_{target_col}")
    if os.path.exists(os.path.join(xgb_dir, "config.json")):
        preds["XGBoost"] = predict_xgboost_all_months(xgb_dir, months, actual_y)

    lstm_dir = os.path.join(CONFIGS_MAIN_DIR, f"lstm_{target_col}")
    if os.path.exists(os.path.join(lstm_dir, "config.json")):
        preds["LSTM"] = predict_lstm_all_months(lstm_dir, months, actual_y)

    return preds


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.set_ylim(*SHARED_YLIM)
    ax.grid(True, linestyle="-", linewidth=0.5, color="#e5e5e5")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#888888")
        spine.set_linewidth(0.8)


def main() -> None:
    df = pd.read_csv(CSV_PATH).sort_values("month").reset_index(drop=True)
    months = df["month"].to_numpy(dtype=float)
    y_gender = df["gender"].to_numpy(dtype=float)
    y_nonzero = df["gender_nonzero"].to_numpy(dtype=float)

    preds_g = collect_all_predictions("gender", months, y_gender)
    preds_gnz = collect_all_predictions("gender_nonzero", months, y_nonzero)

    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8.4), dpi=160, sharex=True, sharey=True)
    fig.patch.set_facecolor("white")

    model_styles = {
        "Linear Regression": ("#2ca02c", "-", 1.6),
        "Naive": ("#7f7f7f", "--", 1.4),
        "SARIMA": ("#9467bd", "-.", 1.4),
        "Prophet": ("#17becf", "--", 1.4),
        "XGBoost": ("#ff7f0e", "--", 1.4),
        "LSTM": ("#e377c2", ":", 1.7),
        "ARIMA": ("#8c564b", "-.", 1.3),
    }

    # Panel 1: gender across all months (no month=120 marker)
    style_axis(ax1)
    ax1.plot(months, y_gender, color="#1f77b4", linewidth=1.8, label="gender")
    for name, (color, ls, lw) in model_styles.items():
        if name in preds_g:
            ax1.plot(months, preds_g[name], color=color, linestyle=ls, linewidth=lw, alpha=0.9, label=name)
    ax1.set_title("Gender index over time", fontsize=12.5, pad=8)
    ax1.set_ylabel("Gender index", fontsize=10.5)
    ax1.legend(loc="upper left", ncol=4, fontsize=8.2, frameon=True, facecolor="white", edgecolor="#cccccc")

    # Panel 2: gender_nonzero across all months (no month=120 marker)
    style_axis(ax2)
    ax2.plot(months, y_nonzero, color="#d62728", linewidth=1.8, label="gender_nonzero")
    for name, (color, ls, lw) in model_styles.items():
        if name in preds_gnz:
            ax2.plot(months, preds_gnz[name], color=color, linestyle=ls, linewidth=lw, alpha=0.9, label=name)
    ax2.set_xlabel("Month (0 = Jan 2015)", fontsize=10.5)
    ax2.set_ylabel("Gender index", fontsize=10.5)
    ax2.legend(loc="upper left", ncol=4, fontsize=8.2, frameon=True, facecolor="white", edgecolor="#cccccc")

    plt.tight_layout()
    plt.savefig(OUT_IMG, dpi=160)
    print(f"Saved chart to {OUT_IMG}")
    plt.show()


if __name__ == "__main__":
    main()