#!/usr/bin/env python3
import os
import time
import math
import logging
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, date, timedelta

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
    """
    Normalize repo URL and extract 'owner/repo' name.
    Example:
        https://github.com/tensorflow/tensorflow.git -> tensorflow/tensorflow
    """
    repo_url_clean = repo_url.replace(".git", "")
    parts = repo_url_clean.rstrip("/").split("/")
    if len(parts) >= 2:
        return f"{parts[-2]}/{parts[-1]}"
    return repo_url_clean


def _github_get(url: str, headers: Dict[str, str], params: Dict, ctx: str):
    """
    Wrapper around requests.get that:
      - handles rate-limit 403 by sleeping until X-RateLimit-Reset and retrying
      - logs useful context
    """
    while True:
        try:
            r = requests.get(url, headers=headers, params=params, timeout=60)
        except requests.RequestException as e:
            logging.error(f"{ctx}: request error: {e}")
            raise

        if r.status_code == 401:
            logging.error(f"{ctx}: bad credentials (401)")
            raise RuntimeError("Bad credentials")

        if r.status_code == 403:
            reset = r.headers.get("X-RateLimit-Reset")
            if reset:
                wait_s = max(60, int(reset) - int(time.time()))
                logging.warning(
                    f"{ctx}: rate-limited (403). "
                    f"Sleeping {wait_s}s until rate-limit reset, then continuing..."
                )
                time.sleep(wait_s)
                continue  # retry same request after sleeping
            else:
                logging.error(f"{ctx}: 403 with no X-RateLimit-Reset header. Cannot safely wait.")
                raise RuntimeError("Rate-limited without reset header")

        # 422 and 404 etc are handled by callers
        return r



SEARCH_URL = "https://api.github.com/search/issues"
MAX_RESULTS_PER_QUERY = 900   # keep < 1000 to stay under search cap
MAX_RECURSION_DEPTH = 20


def _search_issues_window(
    repo_name: str,
    headers: Dict[str, str],
    start_date: date,
    end_date: date,
    depth: int = 0,
) -> List[Dict]:
    """
    Recursively fetch issues for repo_name in [start_date, end_date] using Search API.

    - Ensures each search query returns <= MAX_RESULTS_PER_QUERY by splitting windows.
    - Returns a list of issue rows (dicts) from this window.
    """
    if start_date > end_date:
        return []

    if depth > MAX_RECURSION_DEPTH:
        logging.warning(
            f"[{repo_name}] reached MAX_RECURSION_DEPTH at window "
            f"{start_date}..{end_date}. Proceeding without further splitting."
        )

    start_str = start_date.isoformat()
    end_str = end_date.isoformat()
    q = f"repo:{repo_name} is:issue created:{start_str}..{end_str}"

    ctx = f"[{repo_name}] window {start_str}..{end_str}"

    params = {
        "q": q,
        "sort": "created",
        "order": "asc",
        "per_page": 100,
        "page": 1,
    }

    try:
        r = _github_get(SEARCH_URL, headers, params, ctx)
    except RuntimeError:
        # Already logged
        return []
    except Exception as e:
        logging.error(f"{ctx}: search request failed: {e}")
        return []

    if r.status_code == 404:
        logging.error(f"{ctx}: search endpoint returned 404")
        return []

    if r.status_code == 422:
        # e.g. malformed query or too large window; treat as no data.
        logging.warning(f"{ctx}: got 422 (Unprocessable Entity). Treating as empty window.")
        return []

    r.raise_for_status()
    data = r.json()
    total = data.get("total_count", 0)

    # If this window is too large, split it by date and recurse
    if total > MAX_RESULTS_PER_QUERY and depth < MAX_RECURSION_DEPTH:
        mid = start_date + (end_date - start_date) // 2
        if mid <= start_date:
            # can't split further by date; just proceed and accept search cap
            logging.warning(
                f"{ctx}: total_count={total} but cannot split window smaller. "
                f"Proceeding and may hit search cap (1000)."
            )
        else:
            left_end = mid
            right_start = mid + timedelta(days=1)
            logging.info(
                f"{ctx}: total_count={total} > {MAX_RESULTS_PER_QUERY}. "
                f"Splitting into [{start_date}..{left_end}] and [{right_start}..{end_date}]"
            )
            rows_left = _search_issues_window(repo_name, headers, start_date, left_end, depth + 1)
            rows_right = _search_issues_window(repo_name, headers, right_start, end_date, depth + 1)
            return rows_left + rows_right

    # total_count is manageable; page through results
    rows: List[Dict] = []
    per_page = params["per_page"]
    items = data.get("items", [])
    page = 1

    logging.info(f"{ctx}: total_count={total}, fetching pages...")

    while True:
        for issue in items:
            # Search API already only returns issues (is:issue), so no PR filter needed.
            labels = issue.get("labels") or []
            label_names = [lbl.get("name") for lbl in labels if lbl.get("name")]
            label_str = ";".join(label_names)

            user = issue.get("user") or {}
            row = {
                "issue_id": issue.get("id"),
                "issue_number": issue.get("number"),
                "issue_url": issue.get("html_url") or issue.get("url"),
                "repository_id": repo_name,
                "opened_by_dev_id": user.get("id"),
                "created_at": _safe_dt_iso(issue.get("created_at")),
                "closed_at": _safe_dt_iso(issue.get("closed_at")),
                "labels": label_str,
                "state": issue.get("state"),
                "title": issue.get("title"),
            }
            rows.append(row)

        # Decide if more pages are needed
        if total:
            max_pages = math.ceil(total / per_page)
            if page >= max_pages:
                break
        else:
            # total_count missing - fall back to "stop when items < per_page"
            if len(items) < per_page:
                break

        page += 1
        params["page"] = page

        try:
            r = _github_get(SEARCH_URL, headers, params, ctx + f" page={page}")
        except RuntimeError:
            break
        except Exception as e:
            logging.error(f"{ctx}: request error on page {page}: {e}")
            break

        if r.status_code == 422:
            logging.warning(f"{ctx} page={page}: got 422. Stopping pagination for this window.")
            break

        r.raise_for_status()
        data = r.json()
        items = data.get("items", [])
        if not items:
            break

    logging.info(f"{ctx}: collected {len(rows)} issues in this window")
    return rows


def extract_issues_from_repo_search(
    repo_url: str,
    token: str,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> List[Dict]:
    """
    Fetch ALL issues (open + closed, NO PRs) for a repo using GitHub Search API
    with recursive date windows.
    """
    repo_name = get_repo_name_from_url(repo_url)
    logging.info(f"[{repo_name}] fetching issues via Search API")

    if start_date is None:
        start_date = date(2008, 1, 1)
    if end_date is None:
        end_date = datetime.now(timezone.utc).date()

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }

    return _search_issues_window(repo_name, headers, start_date, end_date, depth=0)



def fetch_issues_for_repos(
    repo_urls: List[str],
    token: str,
    max_workers: int = 1,
) -> List[Dict]:
    """
    Fetch issues for multiple repositories in parallel using Search API.
    Returns a flat list of issue dicts.

    NOTE: max_workers defaults to 1 to avoid hammering the Search rate limit (30 req/min).
          You can try 2 if you see no 403s.
    """
    all_rows: List[Dict] = []
    any_success = False

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut2repo = {
            ex.submit(extract_issues_from_repo_search, url, token): url
            for url in repo_urls
        }
        for fut in as_completed(fut2repo):
            repo_url = fut2repo[fut]
            try:
                rows = fut.result()
                if rows:
                    any_success = True
                    all_rows.extend(rows)
            except Exception as e:
                logging.error(f"[{get_repo_name_from_url(repo_url)}] failed: {e}")

    if not any_success:
        logging.error(
            "No issues collected for any repository – "
            "GitHub may be rate-limiting this token or the search queries."
        )

    return all_rows



if __name__ == "__main__":
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
    from _dotenv import load_dotenv as _load_dotenv
    _load_dotenv()

    #  CONFIG
    GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")

    if not GITHUB_TOKEN:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            datefmt="%m/%d/%Y %H:%M:%S",
            handlers=[logging.StreamHandler()],
        )
        logging.error("GITHUB_TOKEN is empty. Set it in .env (GITHUB_TOKEN=...) or export it before running.")
        raise SystemExit(1)

    _D = _Path(__file__).resolve().parents[1] / "DATA_FINAL"
    (_D / "sdlc").mkdir(parents=True, exist_ok=True)
    (_D / "logs").mkdir(parents=True, exist_ok=True)

    PATH_CVE_MAP = str(_D / "processed" / "cve_fc_vcc_mapping.csv")
    PATH_OUTPUT  = str(_D / "sdlc" / "issues_export.csv")
    LOG_FILE     = str(_D / "logs" / "issues_extraction.log")

    MAX_WORKERS = 1  # keep at 1–2 for Search API

    #  LOGGING 
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
    )

    print("\n" + "=" * 80)
    print("GITHUB ISSUES EXTRACTION via SEARCH API (issues only, PRs excluded)")
    print("=" * 80)

    #  DISCOVER REPOS FROM CVE MAP 
    if not os.path.exists(PATH_CVE_MAP):
        logging.error(f"{PATH_CVE_MAP} not found in current directory.")
        raise SystemExit(1)

    cve_map = pd.read_csv(PATH_CVE_MAP)
    if "repo_url" not in cve_map.columns:
        logging.error(f"{PATH_CVE_MAP} does not contain a 'repo_url' column.")
        raise SystemExit(1)

    repo_counts = cve_map["repo_url"].value_counts()
    all_repos = list(repo_counts.index)

    repo_urls: List[str] = []
    for r in all_repos:
        u = str(r).strip()
        if u.startswith("http"):
            repo_urls.append(u)
        else:
            repo_urls.append(f"https://github.com/{u}")

    print(f"Processing {len(repo_urls)} repositories:")
    for i, raw in enumerate(all_repos, 1):
        print(f"  {i:2d}. {raw} ({repo_counts[raw]} CVEs)")

    all_rows = fetch_issues_for_repos(
        repo_urls=repo_urls,
        token=GITHUB_TOKEN,
        max_workers=MAX_WORKERS,
    )

    if all_rows:
        df = pd.DataFrame(all_rows)
        cols = [
            "repository_id",
            "issue_id",
            "issue_number",
            "issue_url",
            "opened_by_dev_id",
            "created_at",
            "closed_at",
            "state",
            "labels",
            "title",
        ]
        cols = [c for c in cols if c in df.columns]
        df = df[cols]
        df.to_csv(PATH_OUTPUT, index=False)
        print(f"\n Exported {len(df)} issues → {PATH_OUTPUT}")
        logging.info(f"Exported {len(df)} rows to {PATH_OUTPUT}")
    else:
        print("\n No issues collected")
        logging.warning("No issues collected")

    print("\n Complete!")
