import os
import sys
import pandas as pd
from nametrace import NameTracer

BATCH_SIZE = 512

def extract_gender_score(pred: dict) -> float:
    # if not then no gender
    if not pred or not pred.get("is_human"):
        return 0.0

    gender = str(pred.get("gender") or "").strip().lower()
    
    # if model doesnt know the gender then just treat it as 0
    if gender not in ("male", "female"):
        return 0.0

    # try to read confidence score
    conf = pred.get("confidence")
    score = 0.0
    
    # cast float
    score = float(conf["gender"])

    # clamp to 0-1
    score = max(0.0, min(1.0, score))
    # male is -1 female is +1
    return -score if gender == "male" else score


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(0)
    in_csv = sys.argv[1]
    out_csv = sys.argv[2]

    # read input with pandas
    df = pd.read_csv(in_csv)
    # init nametrace with nvidia gpu
    tracer = NameTracer(device="cuda")

    # get list of unique names from the csv df
    unique_names = [
        str(n).strip()
        for n in df["github_name"].dropna().unique()
        if str(n).strip() != ""
    ]

    # dict to fill later because the same name appears multiple times
    gender_lookup: dict[str, float] = {}

    # split in chunks of 512
    for start in range(0, len(unique_names), BATCH_SIZE):
        batch = unique_names[start : start + BATCH_SIZE]
        # call to nametrace
        results = tracer.predict(batch, batch_size=len(batch), topk=1)

        # populate lookup dict
        for name, pred in zip(batch, results):
            gender_lookup[name] = extract_gender_score(pred)

    # fill the original csv
    df["gender"] = (
        df["github_name"]
        .fillna("")
        .astype(str)
        .str.strip()
        .map(gender_lookup)
        .fillna(0.0)
        .astype(float)
    )

    # write file
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_path = f"{out_csv}.tmp"
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_csv)

    print(df["gender"].describe())

if __name__ == "__main__":
    main()