import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")


def main() -> None:
    if len(sys.argv) < 4:
        print("Usage: python train_baselines.py <data.csv> <month_col> <target_col>")
        sys.exit(1)

    csv_path = sys.argv[1]
    month_col = sys.argv[2]
    target_col = sys.argv[3]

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
    print(
        f"Naive (last)              -> MAE: {mean_absolute_error(y_test, naive_pred):.6f} | "
        f"RMSE: {root_mean_squared_error(y_test, naive_pred):.6f}"
    )

    # linear regress
    lr = LinearRegression()
    lr.fit(x_train, y_train)
    lr_pred = lr.predict(x_test)
    print(
        f"Linear Regression         -> MAE: {mean_absolute_error(y_test, lr_pred):.6f} | "
        f"RMSE: {root_mean_squared_error(y_test, lr_pred):.6f} "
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
    print(
        f"ARIMA(1,1,1)              -> MAE: {mean_absolute_error(y_test, arima_pred):.6f} | "
        f"RMSE: {root_mean_squared_error(y_test, arima_pred):.6f}"
    )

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
    print(
        f"SARIMA(1,1,1)(1,1,1,12) -> MAE: {mean_absolute_error(y_test, sarima_pred):.6f} | "
        f"RMSE: {root_mean_squared_error(y_test, sarima_pred):.6f}"
    )


if __name__ == "__main__":
    main()