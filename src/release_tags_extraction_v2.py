#!/usr/bin/env python3
import os
import time
import logging
from typing import List, Optional, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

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


def _fetch_all_releases(repo_name: str, headers: Dict[str, str]) -> Dict[str, Dict]:
    """
    Fetch all releases for a repo and index them by tag_name.
    Returns: {tag_name: {release_id, tag_name, release_created_at, release_published_at, release_html_url}}
    """
    base = f"https://api.github.com/repos/{repo_name}/releases"
    page = 1
    releases_by_tag: Dict[str, Dict] = {}
    t0 = time.time()

    while True:
        params = {"per_page": 100, "page": page}
        try:
            r = requests.get(base, headers=headers, params=params, timeout=60)

            if r.status_code == 403:
                logging.warning(
                    f"[{repo_name}] releases: rate-limited (403). "
                    f"Skipping further releases for this repo in this run."
                )
                break

            if r.status_code == 404:
                # Repo might not have releases enabled; just return empty
                return {}

            r.raise_for_status()
            data = r.json()
            if not data:
                break

            for rel in data:
                tag_name = rel.get("tag_name")
                if not tag_name:
                    continue
                releases_by_tag[tag_name] = {
                    "release_id": rel.get("id"),
                    "tag_name": tag_name,
                    "release_created_at": _safe_dt_iso(rel.get("created_at")),
                    "release_published_at": _safe_dt_iso(rel.get("published_at")),
                    "release_html_url": rel.get("html_url"),
                }

            page += 1

        except requests.RequestException as e:
            logging.error(f"[{repo_name}] error fetching releases on page {page}: {e}")
            break

    dt = time.time() - t0
    logging.info(f"[{repo_name}] fetched {len(releases_by_tag)} releases in {dt:.1f}s")
    return releases_by_tag


def extract_release_tags_from_repo(
    repo_url: str,
    token: str,
    limit: Optional[int] = None,
) -> List[Dict]:
    """
    Fetch tags and associated release info for a single repository via GitHub REST API.
    Returns a list of dicts (one per tag).
    """
    repo_name = get_repo_name_from_url(repo_url)
    logging.info(f"[{repo_name}] fetching release tags")

    headers = {"Authorization": f"token {token}"} if token else {}
    # Prefetch releases once and index them by tag_name
    try:
        releases_by_tag = _fetch_all_releases(repo_name, headers)
    except requests.RequestException as e:
        logging.error(f"[{repo_name}] error fetching releases: {e}")
        releases_by_tag = {}

    base_tags = f"https://api.github.com/repos/{repo_name}/tags"
    page = 1
    rows: List[Dict] = []
    fetched = 0
    t0 = time.time()

    while True:
        params = {"per_page": 100, "page": page}
        try:
            r = requests.get(base_tags, headers=headers, params=params, timeout=60)

            if r.status_code == 401:
                logging.error(f"[{repo_name}] bad credentials (401) when fetching tags")
                break

            if r.status_code == 403:
                logging.warning(
                    f"[{repo_name}] tags: rate-limited (403). "
                    f"Skipping further tags for this repo in this run."
                )
                break

            if r.status_code == 404:
                logging.error(f"[{repo_name}] repo not found (404) when fetching tags")
                break

            r.raise_for_status()
            data = r.json()
            if not data:
                break

            for tag in data:
                fetched += 1
                tag_name = tag.get("name")
                commit = tag.get("commit") or {}
                commit_sha = commit.get("sha")

                # Match to release info if present
                rel_info = releases_by_tag.get(tag_name, {})
                row = {
                    # Basic tag info
                    "tag_name": tag_name,
                    "repository_id": repo_name,
                    "commit_hash": commit_sha,

                    # There is no tag "id" in this REST endpoint, so we use release_id if available
                    "tag_id": rel_info.get("release_id"),

                    # Release-related metadata (if this tag corresponds to a release)
                    "release_id": rel_info.get("release_id"),
                    "release_created_at": rel_info.get("release_created_at"),
                    "release_published_at": rel_info.get("release_published_at"),
                    "release_html_url": rel_info.get("release_html_url"),
                }
                rows.append(row)

                if limit and fetched >= limit:
                    break

            if limit and fetched >= limit:
                break

            page += 1

        except requests.RequestException as e:
            logging.error(f"[{repo_name}] request error fetching tags on page {page}: {e}")
            break

    dt = time.time() - t0
    logging.info(f"[{repo_name}] fetched {len(rows)} tags in {dt:.1f}s")
    return rows


def fetch_release_tags_for_repos(
    repo_urls: List[str],
    token: str,
    max_workers: int = 2,
    limit_per_repo: Optional[int] = None,
) -> List[Dict]:
    """Parallel per-repo fetch for release tags."""
    all_rows: List[Dict] = []
    any_success = False

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut2repo = {
            ex.submit(extract_release_tags_from_repo, u, token, limit_per_repo): u
            for u in repo_urls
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
            "No release tags collected for any repository – "
            "GitHub is probably rate-limiting this token for these endpoints."
        )

    return all_rows


if __name__ == "__main__":
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
    from _dotenv import load_dotenv as _load_dotenv
    _load_dotenv()

    # -------- CONFIG --------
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
    PATH_OUTPUT  = str(_D / "sdlc" / "release_tags_export.csv")
    LOG_FILE     = str(_D / "logs" / "release_tags_extraction.log")

    MAX_WORKERS = 2          # gentle on the API
    LIMIT_PER_REPO = None    # e.g. 200 for testing; None for all tags

    # -------- LOGGING --------
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
    )

    print("\n" + "=" * 80)
    print("RELEASE TAGS EXTRACTION")
    print("=" * 80)

    # -------- DISCOVER REPOS FROM CVE MAP --------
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

    # -------- RUN --------
    all_rows = fetch_release_tags_for_repos(
        repo_urls=repo_urls,
        token=GITHUB_TOKEN,
        max_workers=MAX_WORKERS,
        limit_per_repo=LIMIT_PER_REPO,
    )

    if all_rows:
        df = pd.DataFrame(all_rows)
        cols = [
            "repository_id",
            "tag_id",
            "tag_name",
            "commit_hash",
            "release_id",
            "release_created_at",
            "release_published_at",
            "release_html_url",
        ]
        cols = [c for c in cols if c in df.columns]
        df = df[cols]
        df.to_csv(PATH_OUTPUT, index=False)
        print(f"\n Exported {len(df)} release tags → {PATH_OUTPUT}")
        logging.info(f"Exported {len(df)} rows to {PATH_OUTPUT}")
    else:
        print("\n No release tags collected")
        logging.warning("No release tags collected")

    print("\n Complete!")
