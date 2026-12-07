import os
import sys
import time
from typing import Optional

import pandas as pd
import requests


def load_env_file(env_path: str = ".env") -> None:
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            os.environ.setdefault(key, val)


def sleep_interruptible(seconds: float) -> None:
    end_time = time.monotonic() + max(seconds, 0.0)
    while True:
        remaining = end_time - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(remaining, 0.5))


def fetch_github_name(username: str, session: requests.Session) -> tuple[Optional[str], Optional[str]]:
    url = f"https://api.github.com/users/{username}"

    while True:
        resp = session.get(url, timeout=15)
        remaining_quota = resp.headers.get("x-ratelimit-remaining")

        if resp.status_code == 200:
            data = resp.json()
            raw_name = data.get("name")
            if isinstance(raw_name, str) and raw_name.strip():
                return raw_name.strip(), remaining_quota
            return None, remaining_quota

        if resp.status_code == 404:
            return None, remaining_quota

        if resp.status_code in (403, 429):
            retry_after = resp.headers.get("Retry-After")
            reset_ts = resp.headers.get("x-ratelimit-reset")

            if retry_after and retry_after.isdigit():
                sleep_sec = int(retry_after) + 2
                print(f"\nrate limit hit {sleep_sec}")
                sleep_interruptible(sleep_sec)
                continue

            if remaining_quota == "0" and reset_ts and reset_ts.isdigit():
                sleep_sec = max(int(reset_ts) - int(time.time()) + 2, 5)
                print(f"\nrate limit hit {sleep_sec}")
                sleep_interruptible(sleep_sec)
                continue

            sleep_sec = 65
            print(f"\nrate limit hit {sleep_sec}")
            sleep_interruptible(sleep_sec)
            continue

        resp.raise_for_status()


def write_csv(df: pd.DataFrame, out_csv: str) -> None:
    print("attempting username save")
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    tmp_path = f"{out_csv}.tmp"
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_csv)


def main() -> None:
    load_env_file()
    if len(sys.argv) < 5:
        print("Usage: python script.py <in.csv> <out.csv> <year> <month>")
        sys.exit()

    in_csv = sys.argv[1]
    out_csv = sys.argv[2]
    year = int(sys.argv[3])
    month = int(sys.argv[4])

    source_csv = out_csv if os.path.exists(out_csv) else in_csv
    df = pd.read_csv(source_csv)

    if "github_name" not in df.columns:
        df["github_name"] = pd.NA

    mask = (df["year"] == year) & (df["month"] == month)
    if not mask.any():
        print(f"No rows found for year={year}, month={month}.")
        sys.exit(0)

    # df for already existing names
    known_df = df.dropna(subset=["username", "github_name"])
    known_names = {
        str(row["username"]): str(row["github_name"])
        for _, row in known_df.iterrows()
        if str(row["username"]).strip() != "" and str(row["github_name"]).strip() != ""
    }

    unique_users = [
        str(u)
        for u in df.loc[mask, "username"].dropna().unique()
        if str(u).strip() != ""
    ]
    to_fetch = [u for u in unique_users if u not in known_names]

    print(f"{year}{month:02d} has {mask.sum()} rows and {len(unique_users)} unique users")
    print(f"{len(unique_users) - len(to_fetch)} users already in csv")

    resolved_this_run: dict[str, str] = {}

    def apply_updates() -> None:
        combined_map = {**known_names, **resolved_this_run}
        if not combined_map:
            return
        target_usernames = df.loc[mask, "username"].astype(str)
        updatable = mask & target_usernames.isin(combined_map)
        df.loc[updatable, "github_name"] = target_usernames[updatable].map(combined_map)

    if to_fetch:
        token = os.environ.get("GITHUB_TOKEN", "").strip()
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "username-scrape-research",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"

        session = requests.Session()
        session.headers.update(headers)

        try:
            for idx, username in enumerate(to_fetch, start=1):
                real_name, remaining_quota = fetch_github_name(username, session)
                resolved_this_run[username] = real_name if real_name else username

                if idx % 100 == 0 or idx == len(to_fetch):
                    print(f"fetched {idx}/{len(to_fetch)} (remaining quota: {remaining_quota})")

                sleep_interruptible(0.08)
        except KeyboardInterrupt:
            print("\nctrl+c hit")
        except Exception as exc:
            print(f"\nerror occurred: {exc}")
            raise
        finally:
            apply_updates()
            write_csv(df, out_csv)
            print("usernames saved")
            sys.exit(0)


if __name__ == "__main__":
    main()
