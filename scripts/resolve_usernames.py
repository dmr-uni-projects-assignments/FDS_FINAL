import json
import os
import sys
import time
import pandas as pd
import requests
from typing import Optional

CACHE_FILE = "name_cache.json"

def load_cache(cache_path: str) -> dict:
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache_path: str, cache: dict) -> None:
    tmp_path = f"{cache_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, cache_path)


def fetch_github_name(username: str, session: requests.Session) -> tuple[Optional[str], dict]:
    url = f"https://api.github.com/users/{username}"

    while True:
        resp = session.get(url, timeout=15)

        if resp.status_code == 200:
            data = resp.json()
            return data.get("name"), dict(resp.headers)

        if resp.status_code == 404:
            return None, dict(resp.headers)

        if resp.status_code in (403, 429):
            retry_after = resp.headers.get("Retry-After")
            remaining = resp.headers.get("x-ratelimit-remaining")
            reset_ts = resp.headers.get("x-ratelimit-reset")

            if retry_after and retry_after.isdigit():
                sleep_sec = int(retry_after) + 2
                print(f"\nRate limit hit {sleep_sec}")
                time.sleep(sleep_sec)
                continue

            if remaining == "0" and reset_ts and reset_ts.isdigit():
                sleep_sec = max(int(reset_ts) - int(time.time()) + 2, 5)
                print(f"\nRate limit hit {sleep_sec}")
                time.sleep(sleep_sec)
                continue

            sleep_sec = 65
            print(f"\nRate limit hit {sleep_sec}")
            time.sleep(sleep_sec)
            continue

        resp.raise_for_status()


def main() -> None:
    if len(sys.argv) < 5:
        sys.exit(1)

    in_csv = sys.argv[1]
    out_csv = sys.argv[2]
    year = int(sys.argv[3])
    month = int(sys.argv[4])

    # put results on output csv and keep original intact
    source_csv = out_csv if os.path.exists(out_csv) else in_csv
    df = pd.read_csv(source_csv)

    if "github_name" not in df.columns:
        df["github_name"] = pd.NA

    mask = (df["year"] == year) & (df["month"] == month)
    if not mask.any():
        print(f"No rows found for year={year}, month={month}.")
        sys.exit(0)

    cache = load_cache(CACHE_FILE)
    unique_users = [
        str(u) for u in df.loc[mask, "username"].dropna().unique()
        if str(u).strip() != ""
    ]
    to_fetch = [u for u in unique_users if u not in cache]

    print(f"{year}{month:02d} has {mask.sum()} rows and {len(unique_users)} unique users")
    print(f"{len(unique_users) - len(to_fetch)} users already in cache")

    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if to_fetch:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "oss-gender-research-script",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"

        session = requests.Session()
        session.headers.update(headers)

        for idx, username in enumerate(to_fetch, start=1):
            real_name, resp_headers = fetch_github_name(username, session)
            cache[username] = real_name

            if idx % 50 == 0 or idx == len(to_fetch):
                save_cache(CACHE_FILE, cache)

            remaining = resp_headers.get("x-ratelimit-remaining")
            if idx % 100 == 0 or idx == len(to_fetch):
                print(f"Fetched {idx}/{len(to_fetch)} (remaining quota: {remaining})")

            time.sleep(0.08)

        save_cache(CACHE_FILE, cache)

    # fill names and cached names
    df.loc[mask, "github_name"] = df.loc[mask, "username"].map(
        lambda u: cache.get(str(u)) if pd.notna(u) else None
    )

    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    df.to_csv(out_csv, index=False)
    print(f"Wrote updated dataset ({len(df)} rows) to {out_csv}")


if __name__ == "__main__":
    main()