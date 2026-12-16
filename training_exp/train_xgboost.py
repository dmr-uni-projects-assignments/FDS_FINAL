import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
import xgboost as xgb

warnings.filterwarnings("ignore")

FEATURE_COLS = [
    "month_x",
    "sin_12",
    "cos_12",
    "month_mod_12",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "roll_mean_3",
    "roll_mean_6",
    "roll_mean_12",
    "roll_std_6",
]


def build_features(df: pd.DataFrame, month_col: str, target_col: str) -> pd.DataFrame:
    m = df[month_col].astype(float)
    y = df[target_col].astype(float)

    out = pd.DataFrame({
        "month_x": m,
        "sin_12": np.sin(2.0 * np.pi * m / 12.0),
        "cos_12": np.cos(2.0 * np.pi * m / 12.0),
        "month_mod_12": np.mod(m, 12.0),
        "y": y,
    })

    for lag in (1, 2, 3, 6, 12):
        out[f"lag_{lag}"] = out["y"].shift(lag)

    prev_y = out["y"].shift(1)
    out["roll_mean_3"] = prev_y.rolling(3, min_periods=1).mean()
    out["roll_mean_6"] = prev_y.rolling(6, min_periods=1).mean()
    out["roll_mean_12"] = prev_y.rolling(12, min_periods=1).mean()
    out["roll_std_6"] = prev_y.rolling(6, min_periods=1).std().fillna(0.0)

    return out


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
        print("Usage: python train_xgboost.py <data.csv> <month_col> <target_col> <config_dir>")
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

    feat_df = build_features(df, month_col, target_col)

    train_df = feat_df[feat_df["month_x"] < 120.0].dropna(subset=FEATURE_COLS + ["y"]).copy()
    test_df = feat_df[feat_df["month_x"] >= 120.0].copy()

    if train_df.empty or test_df.empty:
        print(f"split produced empty set (train={len(train_df)}, test={len(test_df)})")
        sys.exit(1)

    model = xgb.XGBRegressor(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
    )
    model.fit(train_df[FEATURE_COLS], train_df["y"])

    test_X = test_df[FEATURE_COLS].ffill().bfill()
    preds = model.predict(test_X)
    y_test = test_df["y"].to_numpy()

    m = compute_metrics(y_test, preds)

    print(
        f"target={target_col} | train rows={len(train_df)} "
        f"(month {train_df['month_x'].min()}..{train_df['month_x'].max()}) | "
        f"test rows={len(test_df)} (month {test_df['month_x'].min()}..{test_df['month_x'].max()})"
    )
    print(
        f"XGBoost -> MAE: {m['mae']:.6f} | RMSE: {m['rmse']:.6f} | "
        f"R: {m['r']:.6f} | R^2: {m['r2']:.6f} | "
        f"MAPE: {m['mape_pct']:.2f}% | DirAcc: {m['dir_acc_pct']:.1f}% | "
        f"MaxErr: {m['max_err']:.6f} | Bias: {m['bias']:+.6f}"
    )

    os.makedirs(config_dir, exist_ok=True)
    model_path = os.path.join(config_dir, "xgb_model.json")
    model.save_model(model_path)

    cfg = {
        "model_type": "xgboost",
        "month_col": month_col,
        "target_col": target_col,
        "split_threshold": 120.0,
        "feature_cols": FEATURE_COLS,
        "history_m": [float(v) for v in df[month_col].tolist()],
        "history_y": [float(v) for v in df[target_col].tolist()],
        "artifact": "xgb_model.json",
        **m,
    }
    cfg_path = os.path.join(config_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"saved xgboost config -> {cfg_path}")


if __name__ == "__main__":
    main()