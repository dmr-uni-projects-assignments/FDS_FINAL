import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import xgboost as xgb

warnings.filterwarnings("ignore")

EXP_START_MONTH = 120.0
EXP_VAL_SPLIT = 138.0

FEATURE_COLS = [
    "month_x",
    "sin_12",
    "cos_12",
    "month_mod_12",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "roll_mean_3",
    "roll_mean_6",
    "roll_std_3",
]


def build_exp_features(df: pd.DataFrame, month_col: str, target_col: str) -> pd.DataFrame:
    m = df[month_col].astype(float)
    y = df[target_col].astype(float)

    out = pd.DataFrame({
        "month_x": m,
        "sin_12": np.sin(2.0 * np.pi * m / 12.0),
        "cos_12": np.cos(2.0 * np.pi * m / 12.0),
        "month_mod_12": np.mod(m, 12.0),
        "y": y,
    })

    for lag in (1, 2, 3, 6):
        out[f"lag_{lag}"] = out["y"].shift(lag)

    prev_y = out["y"].shift(1)
    out["roll_mean_3"] = prev_y.rolling(3, min_periods=1).mean()
    out["roll_mean_6"] = prev_y.rolling(6, min_periods=1).mean()
    out["roll_std_3"] = prev_y.rolling(3, min_periods=1).std().fillna(0.0)
    return out


def main() -> None:
    if len(sys.argv) < 5:
        print("Usage: python train_exp_xgboost.py <data.csv> <month_col> <target_col> <config_dir>")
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

    if len(exp_df) < 6:
        print(f"not enough experimental rows (month >= {EXP_START_MONTH}): found {len(exp_df)}")
        sys.exit(1)

    feat_df = build_exp_features(exp_df, month_col, target_col)
    valid_df = feat_df.dropna(subset=FEATURE_COLS + ["y"]).copy()

    tr_sub = valid_df[valid_df["month_x"] < EXP_VAL_SPLIT]
    te_sub = valid_df[valid_df["month_x"] >= EXP_VAL_SPLIT]

    if len(tr_sub) >= 3 and len(te_sub) >= 1:
        eval_model = xgb.XGBRegressor(
            n_estimators=80,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.5,
            random_state=42,
        )
        eval_model.fit(tr_sub[FEATURE_COLS], tr_sub["y"])
        pred_te = eval_model.predict(te_sub[FEATURE_COLS])
        mae = float(mean_absolute_error(te_sub["y"], pred_te))
        rmse = float(root_mean_squared_error(te_sub["y"], pred_te))
    else:
        mae, rmse = 0.0, 0.0

    full_model = xgb.XGBRegressor(
        n_estimators=80,
        max_depth=2,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.5,
        random_state=42,
    )
    full_model.fit(valid_df[FEATURE_COLS], valid_df["y"])

    os.makedirs(config_dir, exist_ok=True)
    model_path = os.path.join(config_dir, "xgb_model.json")
    full_model.save_model(model_path)

    cfg = {
        "model_type": "xgboost",
        "experiment_regime": "post_ai_month_gte_120",
        "month_col": month_col,
        "target_col": target_col,
        "exp_start_month": EXP_START_MONTH,
        "feature_cols": FEATURE_COLS,
        "history_m": [float(v) for v in exp_df[month_col].tolist()],
        "history_y": [float(v) for v in exp_df[target_col].tolist()],
        "artifact": "xgb_model.json",
        "mae": mae,
        "rmse": rmse,
    }
    cfg_path = os.path.join(config_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(f"[EXP XGBOOST] target={target_col} | train_valid={len(valid_df)} | MAE={mae:.6f}, RMSE={rmse:.6f}")


if __name__ == "__main__":
    main()