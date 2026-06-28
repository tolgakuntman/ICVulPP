#!/usr/bin/env python3
import os
import time
import logging
from typing import List, Dict, Optional, Set, Tuple
from datetime import datetime, date, timedelta, timezone

import pandas as pd
import requests



def _safe_dt_iso(s: Optional[str]) -> Optional[str]:
    """Return ISO8601 string in UTC or None."""
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)
        return dt.isoformat()
    except Exception:
        return None


def get_repo_name_from_url(repo_url: str) -> str:
    """Extract 'owner/repo' from a GitHub URL."""
    repo_url_clean = repo_url.replace(".git", "")
    parts = repo_url_clean.rstrip("/").split("/")
    if len(parts) >= 2:
        return f"{parts[-2]}/{parts[-1]}"
    return repo_url_clean


def _search_prs_once(
    repo_name: str,
    headers: Dict[str, str],
    since: date,
    until: date,
    page: int = 1,
    per_page: int = 100,
    max_403_retries: int = 5,
) -> Tuple[int, List[Dict]]:
    """
    Perform a single Search API call for PRs in a date window.
    Returns (total_count, items_list).

    If we keep getting 403 even after retries, we treat this as "no results for this page"
    so the caller can continue and not crash the whole repo.
    """
    base = "https://api.github.com/search/issues"
    q = f"repo:{repo_name} is:pr created:{since.isoformat()}..{until.isoformat()}"
    params = {
        "q": q,
        "per_page": per_page,
        "page": page,
        "sort": "created",
        "order": "asc",
    }

    attempt = 0
    while True:
        attempt += 1
        r = requests.get(base, headers=headers, params=params, timeout=60)

        #  Rate-limit / forbidden handling 
        if r.status_code == 403:
            reset = r.headers.get("X-RateLimit-Reset")
            now = int(time.time())
            if reset is not None:
                try:
                    wait_s = max(10, int(reset) - now)
                except ValueError:
                    wait_s = 60
            else:
                # maybe secondary rate-limit; backoff by attempts
                wait_s = min(300, 10 * attempt)

            logging.warning(
                f"[{repo_name}] window {since}..{until} page={page}: "
                f"403 (attempt {attempt}/{max_403_retries}). "
                f"Sleeping {wait_s}s then retrying..."
            )
            time.sleep(wait_s)

            if attempt >= max_403_retries:
                logging.error(
                    f"[{repo_name}] window {since}..{until} page={page}: "
                    f"still 403 after {max_403_retries} retries. "
                    f"Skipping this page/window."
                )
                # return "no results" so caller can move on without crashing
                return 0, []

            # otherwise loop and retry
            continue

        # 422 means malformed/unusable query (GitHub quirk). Treat as empty.
        if r.status_code == 422:
            logging.warning(
                f"[{repo_name}] window {since}..{until} page={page}: "
                f"422 Unprocessable Entity. Treating as 0 results for this window."
            )
            return 0, []

        # Any other error: raise, caller decides what to do
        r.raise_for_status()

        data = r.json()
        total_count = int(data.get("total_count", 0))
        items = data.get("items", [])
        return total_count, items


def _collect_prs_for_window(
    repo_name: str,
    headers: Dict[str, str],
    since: date,
    until: date,
    rows: List[Dict],
    seen_ids: Set[int],
    depth: int = 0,
    max_per_query: int = 900,
):
    """
    Recursively collect PRs for a date window, splitting if total_count > max_per_query.
    Uses the Search API and appends rows to `rows`.
    """
    indent = "  " * depth
    total_count, _ = _search_prs_once(repo_name, headers, since, until, page=1)

    if total_count == 0:
        logging.info(
            f"[{repo_name}] {indent}window {since}..{until}: total_count=0, fetching pages..."
        )
        # nothing to fetch
        return

    if total_count > max_per_query:
        # Split window in half and recurse
        mid = since + (until - since) / 2
        mid_date = date.fromisoformat(mid.isoformat())  # ensure date, not datetime
        if mid_date <= since or mid_date >= until:
            # Degenerate: cannot split further
            logging.warning(
                f"[{repo_name}] {indent}window {since}..{until}: total_count={total_count} "
                f"but cannot split further. Proceeding anyway; you may miss some PRs."
            )
        else:
            logging.info(
                f"[{repo_name}] {indent}window {since}..{until}: total_count={total_count} > {max_per_query}. "
                f"Splitting into [{since}..{mid_date}] and [{mid_date+timedelta(days=1)}..{until}]"
            )
            _collect_prs_for_window(
                repo_name, headers, since, mid_date, rows, seen_ids, depth + 1, max_per_query
            )
            _collect_prs_for_window(
                repo_name,
                headers,
                mid_date + timedelta(days=1),
                until,
                rows,
                seen_ids,
                depth + 1,
                max_per_query,
            )
            return

    # total_count in [1, max_per_query] -> paginate and collect
    logging.info(
        f"[{repo_name}] {indent}window {since}..{until}: total_count={total_count}, fetching pages..."
    )
    page = 1
    per_page = 100
    fetched_in_window = 0

    while True:
        _, items = _search_prs_once(
            repo_name,
            headers,
            since,
            until,
            page=page,
            per_page=per_page,
        )

        if not items:
            break

        for it in items:
            pr_id = it.get("id")
            if pr_id in seen_ids:
                continue
            seen_ids.add(pr_id)

            user = it.get("user") or {}
            labels = it.get("labels") or []
            label_names = [lbl.get("name") for lbl in labels if "name" in lbl]
            label_str = ";".join(label_names)

            row = {
                "pr_id": pr_id,
                "repository_id": repo_name,
                "pr_number": it.get("number"),
                "pr_url": it.get("html_url"),
                "title": it.get("title"),
                "state": it.get("state"),
                "created_at": _safe_dt_iso(it.get("created_at")),
                "updated_at": _safe_dt_iso(it.get("updated_at")),
                "closed_at": _safe_dt_iso(it.get("closed_at")),
                "user_id": user.get("id"),
                "user_login": user.get("login"),
                "is_locked": bool(it.get("locked", False)),
                "labels": label_str,
            }
            rows.append(row)
            fetched_in_window += 1

        if len(items) < per_page:
            break
        page += 1

    logging.info(
        f"[{repo_name}] {indent}window {since}..{until}: collected {fetched_in_window} PRs in this window"
    )


def fetch_prs_for_repo(
    repo_url: str,
    token: str,
    overall_since: date,
    overall_until: date,
    max_per_query: int = 900,
) -> List[Dict]:
    """
    Fetch all pull requests (open + closed) for a repo in [overall_since, overall_until]
    using the Search API with recursive date-window splitting.
    """
    repo_name = get_repo_name_from_url(repo_url)
    logging.info(f"[{repo_name}] fetching PRs via Search API")

    headers = {"Authorization": f"token {token}"} if token else {}
    rows: List[Dict] = []
    seen_ids: Set[int] = set()

    _collect_prs_for_window(
        repo_name,
        headers,
        overall_since,
        overall_until,
        rows,
        seen_ids,
        depth=0,
        max_per_query=max_per_query,
    )

    logging.info(
        f"[{repo_name}] finished: collected {len(rows)} unique PRs in total"
    )
    return rows


def fetch_prs_for_repos(
    repo_urls: List[str],
    token: str,
    overall_since: date,
    overall_until: date,
    max_per_query: int = 900,
) -> List[Dict]:
    """
    Sequentially fetch PRs for all repos (sequential is safer with Search rate-limits).
    """
    all_rows: List[Dict] = []
    for i, url in enumerate(repo_urls, 1):
        repo_name = get_repo_name_from_url(url)
        logging.info(f"=== [{i}/{len(repo_urls)}] {repo_name} ===")
        try:
            repo_rows = fetch_prs_for_repo(
                url, token, overall_since, overall_until, max_per_query=max_per_query
            )
            all_rows.extend(repo_rows)
        except Exception as e:
            logging.error(f"[{repo_name}] failed: {e}")
    return all_rows



if __name__ == "__main__":
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
    from _dotenv import load_dotenv as _load_dotenv
    _load_dotenv()

    GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")

    _D = _Path(__file__).resolve().parents[1] / "DATA_FINAL"
    (_D / "sdlc").mkdir(parents=True, exist_ok=True)
    (_D / "logs").mkdir(parents=True, exist_ok=True)

    PATH_CVE_MAP = str(_D / "processed" / "cve_fc_vcc_mapping.csv")
    PATH_OUTPUT  = str(_D / "sdlc" / "pr_export_v3.csv")
    LOG_FILE     = str(_D / "logs" / "pr_extraction_v3.log")

    # global date range
    OVERALL_SINCE = date(2008, 1, 1)
    OVERALL_UNTIL = date.today()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
    )

    print("\n" + "=" * 80)
    print("PULL REQUESTS EXTRACTION (Search API, all PRs, open+closed)")
    print("=" * 80)

    if not GITHUB_TOKEN:
        logging.error(
            "GITHUB_TOKEN is empty. Set it in .env (GITHUB_TOKEN=...) or export it before running."
        )
        raise SystemExit(1)

    if not os.path.exists(PATH_CVE_MAP):
        logging.error(f"{PATH_CVE_MAP} not found in current directory.")
        raise SystemExit(1)

    cve_map = pd.read_csv(PATH_CVE_MAP)
    if "repo_url" not in cve_map.columns:
        logging.error(f"{PATH_CVE_MAP} does not contain a 'repo_url' column.")
        raise SystemExit(1)

    repo_counts = cve_map["repo_url"].value_counts()
    all_repos_raw = list(repo_counts.index)

    repo_urls: List[str] = []
    for r in all_repos_raw:
        u = str(r).strip()
        if u.startswith("http"):
            repo_urls.append(u)
        else:
            repo_urls.append(f"https://github.com/{u}")

    print(f"Processing {len(repo_urls)} repositories:")
    for i, raw in enumerate(all_repos_raw, 1):
        print(f"  {i:2d}. {raw} ({repo_counts[raw]} CVEs)")

    all_rows = fetch_prs_for_repos(
        repo_urls=repo_urls,
        token=GITHUB_TOKEN,
        overall_since=OVERALL_SINCE,
        overall_until=OVERALL_UNTIL,
        max_per_query=900,
    )

    if all_rows:
        df = pd.DataFrame(all_rows)
        df.drop_duplicates(subset=["repository_id", "pr_number"], inplace=True)

        cols = [
            "repository_id",
            "pr_id",
            "pr_number",
            "pr_url",
            "title",
            "state",
            "created_at",
            "updated_at",
            "closed_at",
            "user_id",
            "user_login",
            "is_locked",
            "labels",
        ]
        cols = [c for c in cols if c in df.columns]
        df = df[cols]

        df.to_csv(PATH_OUTPUT, index=False)
        print(f"\n Exported {len(df)} PRs → {PATH_OUTPUT}")
        logging.info(f"Exported {len(df)} rows to {PATH_OUTPUT}")
    else:
        print("\n No PRs collected")
        logging.warning("No PRs collected")

    print("\n Complete!")
