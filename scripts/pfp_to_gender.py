import io
import os
import sys
import time
from typing import Optional

import glob

venv_site = os.path.join(sys.prefix, "Lib", "site-packages")
for dll_dir in glob.glob(os.path.join(venv_site, "nvidia", "*", "bin")):
    if os.path.isdir(dll_dir):
        os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(dll_dir)

import cv2
from insightface.app import FaceAnalysis
import numpy as np
import pandas as pd
import requests
from PIL import Image


def single_line(val: object) -> str:
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return ""
    return " ".join(part.strip() for part in s.splitlines() if part.strip())


def sleep_interruptible(seconds: float) -> None:
    end_time = time.monotonic() + max(seconds, 0.0)
    while True:
        remaining = end_time - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(remaining, 0.5))


def download_bgr(url: str, session: requests.Session) -> Optional[np.ndarray]:
    try:
        resp = session.get(url, timeout=15)
        if resp.status_code != 200:
            return None
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def score_pfp_gender(
    app: FaceAnalysis, bgr_img: np.ndarray, min_det_score: float = 0.65
) -> Optional[float]:
    try:
        faces = app.get(bgr_img)
    except Exception:
        return None

    if not faces:
        return None

    # pick highest-confidence detected face
    best = max(faces, key=lambda f: float(getattr(f, "det_score", 0.0) or 0.0))
    det_score = float(getattr(best, "det_score", 0.0) or 0.0)
    if det_score < min_det_score:
        return None

    # in insightface, gender is typically 1 (male) or 0 (female)
    g_raw = getattr(best, "gender", None)
    if g_raw is None:
        return None

    g_int = int(g_raw)
    # scale gently by detection confidence while keeping sign clear
    conf_weight = min(max((det_score - min_det_score) / (1.0 - min_det_score), 0.35), 1.0)
    if g_int == 1:
        return round(-conf_weight, 6)
    if g_int == 0:
        return round(conf_weight, 6)
    return None


def write_csv(df: pd.DataFrame, out_csv: str) -> None:
    print("attempting pfp gender save")
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    tmp_path = f"{out_csv}.tmp"
    df.to_csv(tmp_path, index=False, na_rep="")
    os.replace(tmp_path, out_csv)


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python infer_gender_from_pfp_all.py <in.csv> <out.csv>")
        sys.exit(1)

    in_csv = sys.argv[1]
    out_csv = sys.argv[2]

    source_csv = out_csv if os.path.exists(out_csv) else in_csv
    df = pd.read_csv(source_csv)

    if "avatar_url" not in df.columns:
        print("missing avatar_url column")
        sys.exit(0)

    df["avatar_clean"] = df["avatar_url"].map(single_line)
    df["gender_num"] = pd.to_numeric(df["gender"], errors="coerce").fillna(0.0)

    mask = (
        (df["gender_num"] == 0.0)
        & (df["avatar_clean"] != "")
        & (df["avatar_clean"] != "RESOLVED_BLANK")
    )

    urls_to_check = [u for u in df.loc[mask, "avatar_clean"].unique() if u]
    print(f"found {mask.sum()} zero-gender rows with candidate pfps across {len(urls_to_check)} unique urls")

    url_scores: dict[str, Optional[float]] = {}
    session = requests.Session()
    session.headers.update({"User-Agent": "pfp-gender-research"})

    try:
        if urls_to_check:
            app = FaceAnalysis(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            app.prepare(ctx_id=0, det_size=(640, 640))

            for idx, url in enumerate(urls_to_check, start=1):
                bgr = download_bgr(url, session)
                if bgr is None:
                    url_scores[url] = None
                else:
                    url_scores[url] = score_pfp_gender(app, bgr)

                if idx % 100 == 0 or idx == len(urls_to_check):
                    print(f"processed {idx}/{len(urls_to_check)} avatars")

                sleep_interruptible(0.03)
    except KeyboardInterrupt:
        print("\nctrl+c hit")
    except Exception as exc:
        print(f"\nerror occurred: {exc}")
    finally:
        updated = 0
        for idx in df[mask].index:
            u = df.at[idx, "avatar_clean"]
            score = url_scores.get(u)
            if score is not None:
                df.at[idx, "gender"] = score
                updated += 1

        df.drop(columns=["avatar_clean", "gender_num"], inplace=True, errors="ignore")
        write_csv(df, out_csv)
        print(f"updated {updated} rows from pfps -> {out_csv}")


if __name__ == "__main__":
    main()