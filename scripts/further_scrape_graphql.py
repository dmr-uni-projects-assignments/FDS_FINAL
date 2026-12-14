import json
import os
import re
import sys
import time
from urllib.parse import parse_qs, urlparse
from typing import Optional
import pandas as pd
import requests

GRAPHQL_URL = "https://api.github.com/graphql"
BATCH_SIZE = 25

PRONOUN_CHAIN_PATTERN = re.compile(
    r"\b[a-z]+(?:/[a-z]+)+\b",
    re.IGNORECASE,
)
TARGET_PRONOUNS = {"she", "her", "he", "him"}

ENRICH_COLS = (
    "avatar_url",
    "bio",
    "pronouns",
    "website_url",
    "social_accounts",
)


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


def single_line(val: object) -> str:
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return ""
    # join lines so newlines don't break csv rows or look messy
    return " ".join(part.strip() for part in s.splitlines() if part.strip())


def is_default_or_blank_pfp(avatar_url: str) -> bool:
    u = single_line(avatar_url)
    if not u or u == "RESOLVED_BLANK":
        return True

    low = u.lower()
    if "/identicons/" in low or "default" in low:
        return True

    try:
        parsed = urlparse(u)
        qs = parse_qs(parsed.query)
        host = parsed.netloc.lower()
        path = parsed.path.lower()

        # gravatar default fallbacks
        if "gravatar.com" in host and "d" in qs:
            d_val = (qs["d"][0] or "").lower()
            if d_val in {"identicon", "mp", "mm", "monsterid", "wavatar", "retro", "robohash", "blank", "404"}:
                return True

        # uploaded github avatars usually include a custom u= hash query param
        if "githubusercontent.com" in host and path.startswith("/u/"):
            if "u" not in qs or not qs["u"][0].strip():
                return True
    except Exception:
        pass

    return False


def normalize_avatar(avatar_url: str) -> str:
    u = single_line(avatar_url)
    if is_default_or_blank_pfp(u):
        return "RESOLVED_BLANK"
    return u


def extract_pronouns(*texts: str) -> str:
    matched_tokens: list[str] = []
    # find all matches
    for text in texts:
        if not text:
            continue
        for match in PRONOUN_CHAIN_PATTERN.finditer(text):
            parts = match.group(0).lower().split("/")
            # only keep whitelisted pronouns
            for part in parts:
                if part in TARGET_PRONOUNS and part not in matched_tokens:
                    matched_tokens.append(part)
    return "; ".join(matched_tokens)


def build_batch_query(usernames: list[str]) -> tuple[str, dict[str, str]]:
    var_defs: list[str] = []
    selections: list[str] = []
    variables: dict[str, str] = {}

    # alias each lookup so one batch checks multiple users
    for idx, username in enumerate(usernames):
        alias = f"u{idx}"
        var_name = f"login{idx}"
        variables[var_name] = username
        var_defs.append(f"${var_name}: String!")
        selections.append(
            f"""
            {alias}: user(login: ${var_name}) {{
              pronouns
              bio
              avatarUrl
              websiteUrl
              socialAccounts(first: 20) {{
                nodes {{
                  provider
                  url
                }}
              }}
            }}
            """.strip()
        )

    query = (
        f"query({', '.join(var_defs)}) {{\n"
        + "\n".join(selections)
        + "\n}"
    )
    return query, variables


def empty_profile() -> dict[str, str]:
    # checked account with no usable pfp -> RESOLVED_BLANK
    return {
        "avatar_url": "RESOLVED_BLANK",
        "bio": "",
        "pronouns": "",
        "website_url": "",
        "social_accounts": "",
    }


def parse_user_node(node: Optional[dict]) -> dict[str, str]:
    # orgs or missing users come back as null
    if not isinstance(node, dict):
        return empty_profile()

    official_pronouns = single_line(node.get("pronouns"))
    bio = single_line(node.get("bio"))
    avatar_url = normalize_avatar(node.get("avatarUrl"))
    website_url = single_line(node.get("websiteUrl"))

    social_entries: list[str] = []
    social_container = node.get("socialAccounts")
    if isinstance(social_container, dict):
        nodes = social_container.get("nodes")
        if isinstance(nodes, list):
            for item in nodes:
                if isinstance(item, dict):
                    provider = single_line(item.get("provider"))
                    s_url = single_line(item.get("url"))
                    if provider and s_url:
                        social_entries.append(f"{provider}:{s_url}")
                    elif s_url:
                        social_entries.append(s_url)

    return {
        "avatar_url": avatar_url,
        "bio": bio,
        "pronouns": extract_pronouns(official_pronouns, bio),
        "website_url": website_url,
        "social_accounts": " | ".join(social_entries),
    }


def fetch_batch_graphql(
    usernames: list[str], session: requests.Session
) -> tuple[dict[str, dict[str, str]], Optional[str]]:
    query, variables = build_batch_query(usernames)
    payload = {"query": query, "variables": variables}

    while True:
        resp = session.post(GRAPHQL_URL, json=payload, timeout=20)
        remaining_quota = resp.headers.get("x-ratelimit-remaining")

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

        # bad status, skip batch and keep going
        if resp.status_code != 200:
            print(f"\nbad http status {resp.status_code}, skipping batch")
            return {u: empty_profile() for u in usernames}, remaining_quota

        try:
            body = resp.json()
        except Exception as exc:
            print(f"\nbad json {exc}, skipping batch")
            return {u: empty_profile() for u in usernames}, remaining_quota

        # graphql can return 200 with errors and still include partial data
        # if isinstance(body, dict) and body.get("errors"):
        #     print(f"\ngraphql errors: {body['errors']}")

        data = body.get("data") if isinstance(body, dict) else None
        results: dict[str, dict[str, str]] = {}
        for idx, username in enumerate(usernames):
            alias = f"u{idx}"
            node = data.get(alias) if isinstance(data, dict) else None
            results[username] = parse_user_node(node)

        return results, remaining_quota


def write_csv(df: pd.DataFrame, out_csv: str) -> None:
    print("attempting profile enrichment save")
    out_dir = os.path.dirname(out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    tmp_path = f"{out_csv}.tmp"
    df.to_csv(tmp_path, index=False, na_rep="")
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

    # clean multiline names and replace NaNs in enrichment cols with empty strings
    if "github_name" in df.columns:
        df["github_name"] = df["github_name"].map(single_line)

    for col in ENRICH_COLS:
        if col not in df.columns:
            df[col] = ""
        else:
            df[col] = df[col].map(single_line)

    df["gender_num"] = pd.to_numeric(df["gender"], errors="coerce").fillna(0.0)
    mask = (df["year"] == year) & (df["month"] == month) & (df["gender_num"] == 0.0)

    if not mask.any():
        print(f"No gender==0 rows found for year={year}, month={month}.")
        df.drop(columns=["gender_num"], inplace=True, errors="ignore")
        write_csv(df, out_csv)
        sys.exit(0)

    # reuse existing (RESOLVED_BLANK counts as already checked)
    already_done_df = df[
        df["username"].notna()
        & (df["username"].astype(str).str.strip() != "")
        & (
            (df["avatar_url"] != "")
            | (df["bio"] != "")
            | (df["pronouns"] != "")
            | (df["website_url"] != "")
            | (df["social_accounts"] != "")
        )
    ]
    known_profiles: dict[str, dict[str, str]] = {}
    for _, row in already_done_df.iterrows():
        u = single_line(row["username"])
        if u and u not in known_profiles:
            known_profiles[u] = {col: single_line(row.get(col)) for col in ENRICH_COLS}

    # unique users with no gender
    zero_users = [
        u
        for u in df.loc[mask, "username"].map(single_line).unique()
        if u != ""
    ]
    to_fetch = [u for u in zero_users if u not in known_profiles]

    print(f"{year}{month:02d} has {mask.sum()} gender==0 rows and {len(zero_users)} unique zero gender users")
    print(f"{len(zero_users) - len(to_fetch)} zero-gender users already have profile data")

    fetched_this_run: dict[str, dict[str, str]] = {}

    def apply_updates() -> None:
        combined = {**known_profiles, **fetched_this_run}
        if not combined:
            return
        target_usernames = df.loc[mask, "username"].map(single_line)
        updatable = mask & target_usernames.isin(combined)
        for col in ENRICH_COLS:
            df.loc[updatable, col] = target_usernames[updatable].map(
                lambda u, c=col: combined[u][c]
            )

    try:
        if to_fetch:
            token = os.environ.get("GITHUB_TOKEN", "").strip()
            if not token:
                print("missing GITHUB_TOKEN")
                sys.exit(0)

            headers = {
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "username-scrape-research",
            }

            session = requests.Session()
            session.headers.update(headers)

            fetched_count = 0
            for start in range(0, len(to_fetch), BATCH_SIZE):
                batch = to_fetch[start : start + BATCH_SIZE]
                batch_results, remaining_quota = fetch_batch_graphql(batch, session)
                fetched_this_run.update(batch_results)
                fetched_count += len(batch)

                if (
                    fetched_count % 100 < BATCH_SIZE
                    or fetched_count == len(to_fetch)
                ):
                    print(
                        f"fetched {fetched_count}/{len(to_fetch)} zero-gender users "
                        f"(remaining points: {remaining_quota})"
                    )

                sleep_interruptible(0.25)
    except KeyboardInterrupt:
        print("\nctrl+c hit")
    except Exception as exc:
        print(f"\nerror occurred: {exc}")
    finally:
        apply_updates()
        df.drop(columns=["gender_num"], inplace=True, errors="ignore")
        write_csv(df, out_csv)
        print("profile enrichment saved")


if __name__ == "__main__":
    main()