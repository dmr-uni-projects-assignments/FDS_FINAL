import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")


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

    # treat month as a numeric x-coordinate and sort chronologically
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

    # naive
    naive_pred = np.full(len(test_df), y_train[-1], dtype=float)
    naive_mae = float(mean_absolute_error(y_test, naive_pred))
    naive_rmse = float(root_mean_squared_error(y_test, naive_pred))
    print(f"Naive (last)              -> MAE: {naive_mae:.6f} | RMSE: {naive_rmse:.6f}")

    # linear regress
    lr = LinearRegression()
    lr.fit(x_train, y_train)
    lr_pred = lr.predict(x_test)
    lr_mae = float(mean_absolute_error(y_test, lr_pred))
    lr_rmse = float(root_mean_squared_error(y_test, lr_pred))
    print(
        f"Linear Regression         -> MAE: {lr_mae:.6f} | RMSE: {lr_rmse:.6f} "
        f"(slope={lr.coef_[0]:.6f}/month, intercept={lr.intercept_:.6f})"
    )

    # arima
    arima = SARIMAX(
        y_train,
        order=(1, 1, 1),
        seasonal_order=(0, 0, 0, 0),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    arima_fit = arima.fit(disp=False, maxiter=300)
    arima_pred = arima_fit.forecast(steps=len(test_df))
    arima_mae = float(mean_absolute_error(y_test, arima_pred))
    arima_rmse = float(root_mean_squared_error(y_test, arima_pred))
    print(f"ARIMA(1,1,1)              -> MAE: {arima_mae:.6f} | RMSE: {arima_rmse:.6f}")

    # sarima
    sarima = SARIMAX(
        y_train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    sarima_fit = sarima.fit(disp=False, maxiter=300)
    sarima_pred = sarima_fit.forecast(steps=len(test_df))
    sarima_mae = float(mean_absolute_error(y_test, sarima_pred))
    sarima_rmse = float(root_mean_squared_error(y_test, sarima_pred))
    print(f"SARIMA(1,1,1)(1,1,1,12) -> MAE: {sarima_mae:.6f} | RMSE: {sarima_rmse:.6f}")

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
            "mae": naive_mae,
            "rmse": naive_rmse,
        },
        "linear_regression": {
            "slope": float(lr.coef_[0]),
            "intercept": float(lr.intercept_),
            "mae": lr_mae,
            "rmse": lr_rmse,
        },
        "arima": {
            "order": [1, 1, 1],
            "seasonal_order": [0, 0, 0, 0],
            "artifact": "arima_model.pkl",
            "mae": arima_mae,
            "rmse": arima_rmse,
        },
        "sarima": {
            "order": [1, 1, 1],
            "seasonal_order": [1, 1, 1, 12],
            "artifact": "sarima_model.pkl",
            "mae": sarima_mae,
            "rmse": sarima_rmse,
        },
    }

    cfg_path = os.path.join(config_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"saved baseline configs -> {cfg_path}")


if __name__ == "__main__":
    main()