import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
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
    # keep month as a real float x-coordinate for irregular/granular future spacing
    m = df[month_col].astype(float)
    y = df[target_col].astype(float)

    out = pd.DataFrame({
        "month_x": m,
        "sin_12": np.sin(2.0 * np.pi * m / 12.0),
        "cos_12": np.cos(2.0 * np.pi * m / 12.0),
        "month_mod_12": np.mod(m, 12.0),
        "y": y,
    })

    # lag features use strictly prior rows
    for lag in (1, 2, 3, 6, 12):
        out[f"lag_{lag}"] = out["y"].shift(lag)

    # shift by 1 first so rolling stats never include the current row's target
    prev_y = out["y"].shift(1)
    out["roll_mean_3"] = prev_y.rolling(3, min_periods=1).mean()
    out["roll_mean_6"] = prev_y.rolling(6, min_periods=1).mean()
    out["roll_mean_12"] = prev_y.rolling(12, min_periods=1).mean()
    out["roll_std_6"] = prev_y.rolling(6, min_periods=1).std().fillna(0.0)

    return out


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

    # shallow trees + regularization to avoid overfitting a small time-series dataset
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

    # fill any early test lag gaps from preceding rows if needed
    test_X = test_df[FEATURE_COLS].ffill().bfill()
    preds = model.predict(test_X)
    y_test = test_df["y"].to_numpy()

    mae = float(mean_absolute_error(y_test, preds))
    rmse = float(root_mean_squared_error(y_test, preds))

    print(
        f"target={target_col} | train rows={len(train_df)} "
        f"(month {train_df['month_x'].min()}..{train_df['month_x'].max()}) | "
        f"test rows={len(test_df)} (month {test_df['month_x'].min()}..{test_df['month_x'].max()})"
    )
    print(f"XGBoost -> MAE: {mae:.6f} | RMSE: {rmse:.6f}")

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
        "mae": mae,
        "rmse": rmse,
    }
    cfg_path = os.path.join(config_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(f"saved xgboost config -> {cfg_path}")


if __name__ == "__main__":
    main()