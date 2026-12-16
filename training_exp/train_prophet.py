import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

warnings.filterwarnings("ignore")

BASE_DATE = pd.Timestamp("2015-01-01")
DAYS_PER_MONTH = 365.25 / 12.0
EXP_START_MONTH = 120.0
EXP_VAL_SPLIT = 138.0


def month_to_datetime(month_series: pd.Series) -> pd.Series:
    return BASE_DATE + pd.to_timedelta(month_series.astype(float) * DAYS_PER_MONTH, unit="D")


def main() -> None:
    if len(sys.argv) < 5:
        print("Usage: python train_exp_prophet.py <data.csv> <month_col> <target_col> <config_dir>")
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

    if len(exp_df) < 4:
        print(f"not enough experimental rows (month >= {EXP_START_MONTH}): found {len(exp_df)}")
        sys.exit(1)

    exp_df["ds"] = month_to_datetime(exp_df[month_col])

    tr_sub = exp_df[exp_df[month_col] < EXP_VAL_SPLIT]
    te_sub = exp_df[exp_df[month_col] >= EXP_VAL_SPLIT]

    if len(tr_sub) >= 3 and len(te_sub) >= 1:
        eval_model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=0.1,
        )
        eval_model.fit(pd.DataFrame({"ds": tr_sub["ds"], "y": tr_sub[target_col].astype(float)}))
        eval_pred = eval_model.predict(pd.DataFrame({"ds": te_sub["ds"]}))["yhat"].to_numpy()
        y_te = te_sub[target_col].to_numpy(dtype=float)
        mae = float(mean_absolute_error(y_te, eval_pred))
        rmse = float(root_mean_squared_error(y_te, eval_pred))
    else:
        mae, rmse = 0.0, 0.0

    full_model = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.1,
    )
    full_model.fit(pd.DataFrame({"ds": exp_df["ds"], "y": exp_df[target_col].astype(float)}))

    os.makedirs(config_dir, exist_ok=True)
    model_path = os.path.join(config_dir, "prophet_model.json")
    with open(model_path, "w", encoding="utf-8") as f:
        f.write(model_to_json(full_model))

    cfg = {
        "model_type": "prophet",
        "experiment_regime": "post_ai_month_gte_120",
        "month_col": month_col,
        "target_col": target_col,
        "base_date": BASE_DATE.strftime("%Y-%m-%d"),
        "days_per_month": DAYS_PER_MONTH,
        "exp_start_month": EXP_START_MONTH,
        "artifact": "prophet_model.json",
        "mae": mae,
        "rmse": rmse,
    }
    cfg_path = os.path.join(config_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(f"[EXP PROPHET] target={target_col} | rows={len(exp_df)} | MAE={mae:.6f}, RMSE={rmse:.6f}")


if __name__ == "__main__":
    main()