import os
import sys
import numpy as np
import pandas as pd


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit()
    in_csv = sys.argv[1]
    out_csv = sys.argv[2]
    
    # make new df
    df = pd.read_csv(in_csv)

    # populate initial df
    df["year"] = pd.to_numeric(df["year"], errors="raise").astype(int)
    df["month"] = pd.to_numeric(df["month"], errors="raise").astype(int)
    df["gender"] = pd.to_numeric(df["gender"], errors="raise").astype(float)

    # find difference between current month and start (jan 2015)
    df["month_idx"] = (df["year"] - 2015) * 12 + (df["month"] - 1)
    # just in case for a lot of bots, delete ambiguous answers and save separately
    df["gender_nonzero"] = df["gender"].where(df["gender"] != 0.0, np.nan)

    # get means per month
    monthly_df = (
        df.groupby("month_idx", as_index=False)
        .agg(
            gender=("gender", "mean"),
            gender_nonzero=("gender_nonzero", "mean"),
        )
        .sort_values("month_idx")
        # save as month in final csv
        .rename(columns={"month_idx": "month"})
    )

    # write file
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{out_csv}.tmp"
    monthly_df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_csv)

if __name__ == "__main__":
    main()