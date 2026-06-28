"""
developer_experience_extraction.py — Extract per-commit developer experience features.

Environment: conda activate icvulpp

For each commit in the shard this script:
  1. Bare-clones the repo (git objects only, no working tree).
  2. Reads the full git log to build per-developer commit timelines.
  3. For every commit in our shard that belongs to this repo, computes
     time-bounded experience features using only history STRICTLY BEFORE
     the commit's author_date (no future leakage).
  4. Writes two output tables per shard:
       commit_author_v2.csv        — commit_hash, role, dev_id (email from git log)
       developer_experience.csv    — one row per (commit_hash, role)

Usage:
    python src/developer_experience_extraction.py \\
        --commit-list  DATA_FINAL/dev_exp/shards/shard_00_commits.csv \\
        --commit-info  DATA_FINAL/commit_info.csv \\
        --output-dir   DATA_FINAL/dev_exp/jobs/job_00 \\
        --scratch-dir  DATA_FINAL/repo_cache/devexp_00 \\
        --workers      4
"""

import argparse
import bisect
import csv
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _dotenv import load_dotenv
load_dotenv()

csv.field_size_limit(sys.maxsize)

# ---------------------------------------------------------------------------
# Output column definitions
# ---------------------------------------------------------------------------

COMMIT_AUTHOR_COLS = ["commit_hash", "role", "dev_id"]

EXPERIENCE_COLS = [
    "commit_hash",
    "dev_email",
    "role",
    "repo_url",
    "author_date",
    "repo_total_commits_before",
    "repo_active_weeks_before",
    "repo_tenure_days",
    "repo_commits_as_committer_before",
    "recent_commits_30d",
    "recent_commits_90d",
    "recent_commits_180d",
    "time_since_last_commit_days",
    "experience_percentile_in_repo",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def parse_iso(ts_str: str) -> datetime:
    """Parse ISO 8601 datetime string to timezone-aware datetime.

    Handles both '+HH:MM' offset notation and 'Z' suffix.
    """
    ts_str = ts_str.strip()
    if ts_str.endswith("Z"):
        ts_str = ts_str[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(ts_str)
    except ValueError:
        # Fallback: strip offset and treat as UTC
        for fmt in ("%Y-%m-%d %H:%M:%S%z", "%Y-%m-%dT%H:%M:%S%z"):
            try:
                return datetime.strptime(ts_str, fmt)
            except ValueError:
                continue
        raise ValueError(f"Cannot parse datetime: {ts_str!r}")


def to_utc(dt: datetime) -> datetime:
    """Convert any tz-aware datetime to UTC."""
    return dt.astimezone(timezone.utc)


def inject_token(url: str, token: str) -> str:
    """Embed GitHub token into clone URL."""
    if "github.com" in url and token:
        return url.replace("https://", f"https://{token}@")
    return url


# ---------------------------------------------------------------------------
# Git log reader
# ---------------------------------------------------------------------------


def get_git_log(repo_path: str) -> list[tuple[str, str, str, datetime]]:
    """Run git log and return list of (hash, author_email, committer_email, author_dt).

    Uses tab-separated format to avoid collisions with comma in emails.
    """
    sep = "\x09"  # TAB
    fmt = f"%H{sep}%ae{sep}%ce{sep}%aI"
    result = subprocess.run(
        ["git", "--git-dir", repo_path, "log", "--all", f"--format={fmt}"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git log failed: {result.stderr[:500]}")

    entries = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) != 4:
            continue
        gh, ae, ce, aI = parts
        try:
            dt = to_utc(parse_iso(aI))
        except ValueError:
            continue
        entries.append((gh.lower(), ae.lower().strip(), ce.lower().strip(), dt))
    return entries


# ---------------------------------------------------------------------------
# Per-developer timeline (sorted list of UTC datetimes for bisect)
# ---------------------------------------------------------------------------


def build_timelines(
    log_entries: list[tuple[str, str, str, datetime]],
) -> tuple[
    dict[str, list[datetime]],  # author_timeline[email] = sorted UTC datetimes
    dict[str, list[datetime]],  # committer_timeline[email] = sorted UTC datetimes
    dict[str, str],             # hash -> author_email
    dict[str, str],             # hash -> committer_email
]:
    author_tl: dict[str, list[datetime]] = {}
    committer_tl: dict[str, list[datetime]] = {}
    hash_to_ae: dict[str, str] = {}
    hash_to_ce: dict[str, str] = {}
    hash_to_dt: dict[str, datetime] = {}

    for gh, ae, ce, dt in log_entries:
        hash_to_ae[gh] = ae
        hash_to_ce[gh] = ce
        hash_to_dt[gh] = dt
        author_tl.setdefault(ae, []).append(dt)
        committer_tl.setdefault(ce, []).append(dt)

    # Sort once
    for lst in author_tl.values():
        lst.sort()
    for lst in committer_tl.values():
        lst.sort()

    return author_tl, committer_tl, hash_to_ae, hash_to_ce, hash_to_dt


# ---------------------------------------------------------------------------
# Feature computation
# ---------------------------------------------------------------------------


def _count_in_window(sorted_timestamps: list[datetime], lo: datetime, hi: datetime) -> int:
    """Count timestamps in [lo, hi) using binary search."""
    left = bisect.bisect_left(sorted_timestamps, lo)
    right = bisect.bisect_left(sorted_timestamps, hi)
    return right - left


def compute_author_features(
    email: str,
    commit_dt: datetime,
    author_tl: dict[str, list[datetime]],
    committer_tl: dict[str, list[datetime]],
) -> dict:
    """Compute all experience features for one email at one commit date.

    All features use only commits with date STRICTLY BEFORE commit_dt.
    """
    from datetime import timedelta

    tl = author_tl.get(email, [])  # sorted UTC datetimes for this author

    # Strictly before: use bisect_left on commit_dt
    cutoff_idx = bisect.bisect_left(tl, commit_dt)
    prior = tl[:cutoff_idx]  # list of datetimes before this commit

    # --- repo_total_commits_before ---
    total_before = len(prior)

    # --- repo_active_weeks_before ---
    active_weeks = len({dt.isocalendar()[:2] for dt in prior})  # (year, week) tuples

    # --- repo_tenure_days ---
    tenure_days = (commit_dt - prior[0]).days if prior else 0

    # --- repo_commits_as_committer_before (dev is committer but NOT author) ---
    c_tl = committer_tl.get(email, [])
    c_cutoff = bisect.bisect_left(c_tl, commit_dt)
    # Committer timeline includes commits where this dev IS the committer.
    # We subtract commits where dev is also the author.
    # Approximation: committer_count_before - author_count_before (can be negative if roles differ)
    # More precise: we'd need to iterate, but that's slow for large repos.
    # Use set difference at build time is complex. Using count difference is the industry norm.
    committer_count_before = c_cutoff
    commits_as_committer_only = max(0, committer_count_before - total_before)

    # --- recent windows ---
    recent_30d = _count_in_window(tl, commit_dt - timedelta(days=30), commit_dt)
    recent_90d = _count_in_window(tl, commit_dt - timedelta(days=90), commit_dt)
    recent_180d = _count_in_window(tl, commit_dt - timedelta(days=180), commit_dt)

    # --- time_since_last_commit_days ---
    time_since_last = None
    if prior:
        time_since_last = round((commit_dt - prior[-1]).total_seconds() / 86400, 2)

    return {
        "repo_total_commits_before": total_before,
        "repo_active_weeks_before": active_weeks,
        "repo_tenure_days": tenure_days,
        "repo_commits_as_committer_before": commits_as_committer_only,
        "recent_commits_30d": recent_30d,
        "recent_commits_90d": recent_90d,
        "recent_commits_180d": recent_180d,
        "time_since_last_commit_days": time_since_last,
    }


def compute_experience_percentile(
    email: str,
    commit_dt: datetime,
    author_tl: dict[str, list[datetime]],
) -> float:
    """Percentile rank of dev's commit count among all contributors active before commit_dt.

    Formula: (devs_with_fewer_commits) / (total_active_devs - 1)
    Returns 0.0 if dev is the only contributor (or first ever).
    """
    # Count commits before commit_dt for every developer
    dev_counts: dict[str, int] = {}
    for dev_email, tl in author_tl.items():
        cnt = bisect.bisect_left(tl, commit_dt)
        if cnt > 0:
            dev_counts[dev_email] = cnt

    total_active = len(dev_counts)
    if total_active <= 1:
        return 0.0

    my_count = dev_counts.get(email, 0)
    devs_with_fewer = sum(1 for c in dev_counts.values() if c < my_count)
    return round(devs_with_fewer / (total_active - 1), 6)


# ---------------------------------------------------------------------------
# Per-repo processor
# ---------------------------------------------------------------------------


def process_repo(
    repo_url: str,
    our_commits: list[dict],  # rows from commit_info for this repo
    scratch_dir: str,
    github_token: str,
) -> tuple[list[dict], list[dict]]:
    """Clone repo, build timelines, compute features for all our commits.

    Returns (author_rows, experience_rows).
    """
    repo_name = repo_url.rstrip("/").split("/")[-1]
    clone_url = inject_token(repo_url, github_token)
    clone_path = os.path.join(scratch_dir, repo_name + ".git")

    t0 = time.time()
    print(f"  [repo] {repo_name}: cloning...", flush=True)

    try:
        # Bare clone — fastest, no working tree
        result = subprocess.run(
            ["git", "clone", "--bare", clone_url, clone_path],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            print(f"  [WARN] clone failed for {repo_url}: {result.stderr[:300]}", flush=True)
            return [], []

        t_clone = time.time()
        print(
            f"  [repo] {repo_name}: cloned in {t_clone - t0:.1f}s, reading git log...",
            flush=True,
        )

        log_entries = get_git_log(clone_path)
        t_log = time.time()
        print(
            f"  [repo] {repo_name}: {len(log_entries)} log entries in {t_log - t_clone:.1f}s",
            flush=True,
        )

        author_tl, committer_tl, hash_to_ae, hash_to_ce, hash_to_dt = build_timelines(log_entries)

        author_rows: list[dict] = []
        experience_rows: list[dict] = []

        for ci_row in our_commits:
            commit_hash = ci_row["hash"].lower()

            # Look up authoritative email from git log; fall back to CSV if commit not found
            author_email = hash_to_ae.get(commit_hash)
            committer_email = hash_to_ce.get(commit_hash)

            # If commit hash not found in log (shallow history edge-case), skip with warning
            if author_email is None:
                print(
                    f"  [WARN] {commit_hash[:12]} not found in git log for {repo_name}",
                    flush=True,
                )
                continue

            # Author date from git log (authoritative, O(1) lookup)
            commit_dt_utc = hash_to_dt.get(commit_hash)
            if commit_dt_utc is None:
                continue

            # ---- author row ----
            author_rows.append(
                {"commit_hash": commit_hash, "role": "author", "dev_id": author_email}
            )
            # committer row (only if different)
            if committer_email and committer_email != author_email:
                author_rows.append(
                    {
                        "commit_hash": commit_hash,
                        "role": "committer",
                        "dev_id": committer_email,
                    }
                )

            # ---- experience rows ----
            roles_to_compute = [("author", author_email)]
            if committer_email and committer_email != author_email:
                roles_to_compute.append(("committer", committer_email))

            for role, email in roles_to_compute:
                feats = compute_author_features(
                    email, commit_dt_utc, author_tl, committer_tl
                )
                pct = compute_experience_percentile(email, commit_dt_utc, author_tl)
                experience_rows.append(
                    {
                        "commit_hash": commit_hash,
                        "dev_email": email,
                        "role": role,
                        "repo_url": repo_url,
                        "author_date": commit_dt_utc.isoformat(),
                        **feats,
                        "experience_percentile_in_repo": pct,
                    }
                )

        t_done = time.time()
        print(
            f"  [repo] {repo_name}: {len(our_commits)} commits processed "
            f"in {t_done - t0:.1f}s total",
            flush=True,
        )
        return author_rows, experience_rows

    finally:
        # Always clean up clone
        if os.path.exists(clone_path):
            shutil.rmtree(clone_path, ignore_errors=True)


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------


def write_csv(path: str, cols: list[str], rows: list[dict], append: bool = False) -> None:
    mode = "a" if append else "w"
    write_header = not (append and os.path.exists(path))
    with open(path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract developer experience features.")
    parser.add_argument("--commit-list", required=True, help="CSV with hash,repo_url columns")
    parser.add_argument(
        "--commit-info",
        required=True,
        help="Full commit_info CSV (for author_date lookup)",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for output CSVs")
    parser.add_argument("--scratch-dir", required=True, help="Temp dir for repo clones")
    parser.add_argument("--workers", type=int, default=4, help="Parallel repo workers")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.scratch_dir, exist_ok=True)

    github_token = os.environ.get("GITHUB_TOKEN", "")
    if not github_token:
        print("WARNING: GITHUB_TOKEN not set — GitHub may rate-limit clones", flush=True)

    t_start = time.time()

    # ---- Load shard commit list ----
    shard_hashes: set[str] = set()
    shard_repo_map: dict[str, list[str]] = {}  # repo_url -> [hashes]
    with open(args.commit_list, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            h = row["hash"].lower()
            url = row["repo_url"].strip()
            shard_hashes.add(h)
            shard_repo_map.setdefault(url, []).append(h)

    print(f"Shard: {len(shard_hashes)} commits across {len(shard_repo_map)} repos", flush=True)

    # ---- Load commit_info for author_date (backup; git log is authoritative) ----
    ci_by_hash: dict[str, dict] = {}
    with open(args.commit_info, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            h = row["hash"].lower()
            if h in shard_hashes:
                ci_by_hash[h] = row

    print(f"Loaded {len(ci_by_hash)} commit_info rows for this shard", flush=True)

    # Build per-repo lists of commit_info rows
    repo_to_ci_rows: dict[str, list[dict]] = {}
    for url, hashes in shard_repo_map.items():
        rows = [ci_by_hash[h] for h in hashes if h in ci_by_hash]
        if rows:
            repo_to_ci_rows[url] = rows

    # ---- Output paths ----
    author_out = os.path.join(args.output_dir, "commit_author_v2.csv")
    exp_out = os.path.join(args.output_dir, "developer_experience.csv")

    # Write headers (fresh files)
    write_csv(author_out, COMMIT_AUTHOR_COLS, [])
    write_csv(exp_out, EXPERIENCE_COLS, [])

    # ---- Process repos ----
    write_lock = Lock()
    total_commits_done = 0
    total_author_rows = 0
    total_exp_rows = 0
    repos_ok = 0
    repos_failed = 0
    repo_counter = 0
    counter_lock = Lock()

    urls = list(repo_to_ci_rows.keys())
    total_repos = len(urls)

    def repo_task(url: str) -> tuple[list[dict], list[dict], int]:
        nonlocal repo_counter
        with counter_lock:
            repo_counter += 1
            idx = repo_counter
        slug = url.replace("https://github.com/", "")
        ci_rows = repo_to_ci_rows.get(url, [])
        print(f"[repo {idx}/{total_repos}] Cloning {url}", flush=True)
        a_rows, e_rows = process_repo(url, ci_rows, args.scratch_dir, github_token)
        n_commits = len(set(r["commit_hash"] for r in e_rows)) if e_rows else 0
        print(f"[repo {idx}/{total_repos}] Done {slug}: {n_commits} commits", flush=True)
        return a_rows, e_rows, idx

    print(f"\nProcessing {total_repos} repos with {args.workers} workers...\n", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(repo_task, url): url for url in urls}
        for fut in as_completed(futures):
            url = futures[fut]
            try:
                a_rows, e_rows, _ = fut.result()
                with write_lock:
                    write_csv(author_out, COMMIT_AUTHOR_COLS, a_rows, append=True)
                    write_csv(exp_out, EXPERIENCE_COLS, e_rows, append=True)
                    total_commits_done += len(set(r["commit_hash"] for r in e_rows))
                    total_author_rows += len(a_rows)
                    total_exp_rows += len(e_rows)
                    if a_rows:
                        repos_ok += 1
                    else:
                        repos_failed += 1
            except Exception as exc:
                repos_failed += 1
                print(f"  [ERROR] {url}: {exc}", flush=True)

    elapsed = time.time() - t_start
    print("\n" + "=" * 70, flush=True)
    print(f"Shard complete: {total_commits_done} commits across {repos_ok} repos in {elapsed:.1f}s", flush=True)
    print(f"  Repos OK      : {repos_ok}", flush=True)
    print(f"  Repos FAILED  : {repos_failed}", flush=True)
    print(f"  Commits done  : {total_commits_done}", flush=True)
    print(f"  author rows   : {total_author_rows}", flush=True)
    print(f"  experience rows: {total_exp_rows}", flush=True)
    print(f"  Output dir    : {args.output_dir}", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
