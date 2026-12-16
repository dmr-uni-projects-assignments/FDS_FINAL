import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")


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


def format_metrics(m: dict[str, float]) -> str:
    return (
        f"MAE: {m['mae']:.6f} | RMSE: {m['rmse']:.6f} | "
        f"R: {m['r']:.6f} | R^2: {m['r2']:.6f} | "
        f"MAPE: {m['mape_pct']:.2f}% | DirAcc: {m['dir_acc_pct']:.1f}% | "
        f"MaxErr: {m['max_err']:.6f} | Bias: {m['bias']:+.6f}"
    )


def main() -> None:
    if len(sys.argv) < 5:
        print("Usage: python train_baselines.py <data.csv> <month_col> <target_col> <config_dir>")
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

    train_df = df[df[month_col] < 120.0]
    test_df = df[df[month_col] >= 120.0]

    if train_df.empty or test_df.empty:
        print(f"split produced empty set (train={len(train_df)}, test={len(test_df)})")
        sys.exit(1)

    x_train = train_df[[month_col]].to_numpy()
    y_train = train_df[target_col].to_numpy()
    x_test = test_df[[month_col]].to_numpy()
    y_test = test_df[target_col].to_numpy()

    print(
        f"target={target_col} | train rows={len(train_df)} "
        f"(month {train_df[month_col].min()}..{train_df[month_col].max()}) | "
        f"test rows={len(test_df)} (month {test_df[month_col].min()}..{test_df[month_col].max()})"
    )

    naive_pred = np.full(len(test_df), y_train[-1], dtype=float)
    naive_m = compute_metrics(y_test, naive_pred)
    print(f"Naive (last)              -> {format_metrics(naive_m)}")

    lr = LinearRegression()
    lr.fit(x_train, y_train)
    lr_pred = lr.predict(x_test)
    lr_m = compute_metrics(y_test, lr_pred)
    print(
        f"Linear Regression         -> {format_metrics(lr_m)} "
        f"(slope={lr.coef_[0]:.6f}/month, intercept={lr.intercept_:.6f})"
    )

    arima = SARIMAX(
        y_train,
        order=(1, 1, 1),
        seasonal_order=(0, 0, 0, 0),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    arima_fit = arima.fit(disp=False, maxiter=300)
    arima_pred = arima_fit.forecast(steps=len(test_df))
    arima_m = compute_metrics(y_test, arima_pred)
    print(f"ARIMA(1,1,1)              -> {format_metrics(arima_m)}")

    sarima = SARIMAX(
        y_train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    sarima_fit = sarima.fit(disp=False, maxiter=300)
    sarima_pred = sarima_fit.forecast(steps=len(test_df))
    sarima_m = compute_metrics(y_test, sarima_pred)
    print(f"SARIMA(1,1,1)(1,1,1,12) -> {format_metrics(sarima_m)}")

    os.makedirs(config_dir, exist_ok=True)
    arima_fit.save(os.path.join(config_dir, "arima_model.pkl"))
    sarima_fit.save(os.path.join(config_dir, "sarima_model.pkl"))

    cfg = {
        "model_family": "baselines",
        "month_col": month_col,
        "target_col": target_col,
        "split_threshold": 120.0,
        "last_train_month": float(train_df[month_col].iloc[-1]),
        "last_train_value": float(y_train[-1]),
        "history_m": [float(v) for v in df[month_col].tolist()],
        "history_y": [float(v) for v in df[target_col].tolist()],
        "naive": {
            "last_value": float(y_train[-1]),
            **naive_m,
        },
        "linear_regression": {
            "slope": float(lr.coef_[0]),
            "intercept": float(lr.intercept_),
            **lr_m,
        },
        "arima": {
            "order": [1, 1, 1],
            "seasonal_order": [0, 0, 0, 0],
            "artifact": "arima_model.pkl",
            **arima_m,
        },
        "sarima": {
            "order": [1, 1, 1],
            "seasonal_order": [1, 1, 1, 12],
            "artifact": "sarima_model.pkl",
            **sarima_m,
        },
    }

    cfg_path = os.path.join(config_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"saved baseline configs -> {cfg_path}")


if __name__ == "__main__":
    main()