import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

warnings.filterwarnings("ignore")

BASE_DATE = pd.Timestamp("2015-01-01")
DAYS_PER_MONTH = 365.25 / 12.0


def month_to_datetime(month_series: pd.Series) -> pd.Series:
    return BASE_DATE + pd.to_timedelta(month_series.astype(float) * DAYS_PER_MONTH, unit="D")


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


def main() -> None:
    if len(sys.argv) < 5:
        print("Usage: python train_prophet.py <data.csv> <month_col> <target_col> <config_dir>")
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
    df["ds"] = month_to_datetime(df[month_col])

    train_df = df[df[month_col] < 120.0].copy()
    test_df = df[df[month_col] >= 120.0].copy()

    if train_df.empty or test_df.empty:
        print(f"split produced empty set (train={len(train_df)}, test={len(test_df)})")
        sys.exit(1)

    p_train = pd.DataFrame({
        "ds": train_df["ds"],
        "y": train_df[target_col].astype(float),
    })
    p_test = pd.DataFrame({
        "ds": test_df["ds"],
    })

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
    )
    model.fit(p_train)

    forecast = model.predict(p_test)
    pred = forecast["yhat"].to_numpy()
    y_test = test_df[target_col].to_numpy()

    m = compute_metrics(y_test, pred)

    print(
        f"target={target_col} | train rows={len(train_df)} "
        f"(month {train_df[month_col].min()}..{train_df[month_col].max()}) | "
        f"test rows={len(test_df)} (month {test_df[month_col].min()}..{test_df[month_col].max()})"
    )
    print(
        f"Prophet -> MAE: {m['mae']:.6f} | RMSE: {m['rmse']:.6f} | "
        f"R: {m['r']:.6f} | R^2: {m['r2']:.6f} | "
        f"MAPE: {m['mape_pct']:.2f}% | DirAcc: {m['dir_acc_pct']:.1f}% | "
        f"MaxErr: {m['max_err']:.6f} | Bias: {m['bias']:+.6f}"
    )

    os.makedirs(config_dir, exist_ok=True)
    model_path = os.path.join(config_dir, "prophet_model.json")
    with open(model_path, "w", encoding="utf-8") as f:
        f.write(model_to_json(model))

    cfg = {
        "model_type": "prophet",
        "month_col": month_col,
        "target_col": target_col,
        "base_date": BASE_DATE.strftime("%Y-%m-%d"),
        "days_per_month": DAYS_PER_MONTH,
        "split_threshold": 120.0,
        "artifact": "prophet_model.json",
        **m,
    }
    cfg_path = os.path.join(config_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"saved prophet config -> {cfg_path}")


if __name__ == "__main__":
    main()