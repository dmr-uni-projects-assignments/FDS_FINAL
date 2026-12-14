import os
import re
import sys
import time
from typing import Optional
import pandas as pd
import requests

PRONOUN_CHAIN_PATTERN = re.compile(
    r"\b[a-z]+(?:/[a-z]+)+\b",
    re.IGNORECASE,
)
TARGET_PRONOUNS = {"she", "her", "he", "him"}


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


def request_json_with_retry(
    url: str, session: requests.Session, allow_404: bool = False
) -> tuple[Optional[object], Optional[str], int]:
    while True:
        resp = session.get(url, timeout=15)
        remaining_quota = resp.headers.get("x-ratelimit-remaining")

        # good
        if resp.status_code == 200:
            return resp.json(), remaining_quota, 200

        # bad
        if resp.status_code == 404 and allow_404:
            return None, remaining_quota, 404

        # ratelimited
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


def extract_pronouns(bio: str) -> str:
    if not bio:
        return ""
    matched_tokens: list[str] = []
    # find all matches
    for match in PRONOUN_CHAIN_PATTERN.finditer(bio):
        parts = match.group(0).lower().split("/")
        # only keep whitelisted pronouns
        for part in parts:
            if part in TARGET_PRONOUNS and part not in matched_tokens:
                matched_tokens.append(part)
    return "; ".join(matched_tokens)


def fetch_profile_enrichment(username: str, session: requests.Session) -> tuple[dict[str, str], Optional[str]]:
    user_url = f"https://api.github.com/users/{username}"
    user_data, remaining_quota, status = request_json_with_retry(
        user_url, session, allow_404=True
    )

    # treat profile as blank if missing
    if status == 404 or not isinstance(user_data, dict):
        return {
            "avatar_url": "",
            "bio": "",
            "pronouns": "",
            "twitter_username": "",
            "blog": "",
            "social_accounts": "",
        }, remaining_quota

    bio = str(user_data.get("bio") or "").strip()
    avatar_url = str(user_data.get("avatar_url") or "").strip()
    twitter_username = str(user_data.get("twitter_username") or "").strip()
    blog = str(user_data.get("blog") or "").strip()

    # extra request for social media
    socials_url = f"https://api.github.com/users/{username}/social_accounts"
    socials_data, socials_quota, socials_status = request_json_with_retry(
        socials_url, session, allow_404=True
    )
    if socials_quota is not None:
        remaining_quota = socials_quota

    social_entries: list[str] = []
    if socials_status == 200 and isinstance(socials_data, list):
        for item in socials_data:
            if isinstance(item, dict):
                provider = str(item.get("provider") or "").strip()
                s_url = str(item.get("url") or "").strip()
                if provider and s_url:
                    social_entries.append(f"{provider}:{s_url}")
                elif s_url:
                    social_entries.append(s_url)

    return {
        "avatar_url": avatar_url,
        "bio": bio,
        "pronouns": extract_pronouns(bio),
        "twitter_username": twitter_username,
        "blog": blog,
        "social_accounts": " | ".join(social_entries),
    }, remaining_quota


def write_csv(df: pd.DataFrame, out_csv: str) -> None:
    print("attempting profile enrichment save")
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    tmp_path = f"{out_csv}.tmp"
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, out_csv)


def main() -> None:
    load_env_file()
    if len(sys.argv) < 5:
        sys.exit(0)

    in_csv = sys.argv[1]
    out_csv = sys.argv[2]
    year = int(sys.argv[3])
    month = int(sys.argv[4])

    source_csv = out_csv if os.path.exists(out_csv) else in_csv
    df = pd.read_csv(source_csv)

    for col in (
        "avatar_url",
        "bio",
        "pronouns",
        "twitter_username",
        "blog",
        "social_accounts",
    ):
        if col not in df.columns:
            df[col] = ""

    df["gender_num"] = pd.to_numeric(df["gender"], errors="coerce").fillna(0.0)
    mask = (df["year"] == year) & (df["month"] == month) & (df["gender_num"] == 0.0)

    if not mask.any():
        print(f"No gender==0 rows found for year={year}, month={month}.")
        df.drop(columns=["gender_num"], inplace=True, errors="ignore")
        write_csv(df, out_csv)
        sys.exit(0)

    # reuse existing
    already_done_df = df[
        df["username"].notna()
        & (df["username"].astype(str).str.strip() != "")
        & (
            (df["avatar_url"].fillna("").astype(str).str.strip() != "")
            | (df["bio"].fillna("").astype(str).str.strip() != "")
            | (df["social_accounts"].fillna("").astype(str).str.strip() != "")
        )
    ]
    known_profiles: dict[str, dict[str, str]] = {}
    for _, row in already_done_df.iterrows():
        u = str(row["username"]).strip()
        if u not in known_profiles:
            known_profiles[u] = {
                "avatar_url": str(row.get("avatar_url") or ""),
                "bio": str(row.get("bio") or ""),
                "pronouns": str(row.get("pronouns") or ""),
                "twitter_username": str(row.get("twitter_username") or ""),
                "blog": str(row.get("blog") or ""),
                "social_accounts": str(row.get("social_accounts") or ""),
            }

    # unique users with no gender
    zero_users = [
        str(u).strip()
        for u in df.loc[mask, "username"].dropna().unique()
        if str(u).strip() != ""
    ]
    to_fetch = [u for u in zero_users if u not in known_profiles]

    print(f"{year}{month:02d} has {mask.sum()} gender==0 rows and {len(zero_users)} unique zero gender users")
    print(f"{len(zero_users) - len(to_fetch)} zero-gender users already have profile data")

    fetched_this_run: dict[str, dict[str, str]] = {}

    def apply_updates() -> None:
        combined = {**known_profiles, **fetched_this_run}
        if not combined:
            return
        target_usernames = df.loc[mask, "username"].astype(str).str.strip()
        updatable = mask & target_usernames.isin(combined)
        for col in (
            "avatar_url",
            "bio",
            "pronouns",
            "twitter_username",
            "blog",
            "social_accounts",
        ):
            df.loc[updatable, col] = target_usernames[updatable].map(
                lambda u, c=col: combined[u][c]
            )

    try:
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

            for idx, username in enumerate(to_fetch, start=1):
                profile_info, remaining_quota = fetch_profile_enrichment(username, session)
                fetched_this_run[username] = profile_info

                if idx % 100 == 0 or idx == len(to_fetch):
                    print(
                        f"fetched {idx}/{len(to_fetch)} zero-gender users "
                        f"(remaining quota: {remaining_quota})"
                    )

                sleep_interruptible(0.08)
    except KeyboardInterrupt:
        print("\nctrl+c hit")
    except Exception as exc:
        print(f"\nerror occurred: {exc}")
        raise
    finally:
        apply_updates()
        df.drop(columns=["gender_num"], inplace=True, errors="ignore")
        write_csv(df, out_csv)
        print("profile enrichment saved")


if __name__ == "__main__":
    main()