#!/usr/bin/env python3
"""
sample_normal_commits.py — Phase 1: Normal Commit Sampling

Samples non-CVE commits from repos in cve_fc_vcc_mapping.csv as negative
training examples for the GNN binary classifier.

Sampling strategy (McIntosh & Kamei TSE 2018; Tantithamthavorn TSE 2019):
  - Repo-stratified: per-repo target = RATIO × repo_vcc_count
  - Time-stratified within each repo: match VCC year distribution
  - Exclude: VCC hashes, FC hashes, commits ±1 adjacent to any FC
  - Sensitivity baseline: also produce a uniform random sample

Output per job (data/normal_commits/):
  normal_commits_job_{N}.csv          — time-stratified (primary)
  normal_commits_uniform_job_{N}.csv  — uniform random (sensitivity)
  status_job_{N}.json                 — live progress for monitoring

Usage:
  python src/sample_normal_commits.py --job-id 0 --num-jobs 5 --workers 4
  # or use run_normal_sampling.sh to launch all 5 jobs in parallel
"""

import argparse
import ast
import hashlib
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
from git import Repo

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Explicit URL skip list (blobless-clone issues in v4)
_SKIP_URL_SET: Set[str] = {
    'https://github.com/torvalds/linux',
    'https://github.com/mjg59/linux',
    'https://github.com/gregkh/linux',
    'https://github.com/ruscur/linux',
}

RATIO = 5  # VCC : normal ratio — Tantithamthavorn et al. TSE 2019

OUTPUT_COLS = ['hash', 'repo_url', 'author_date', 'commit_type']


def is_skipped(repo_url: str) -> bool:
    """
    Return True if this repo should be excluded from sampling.
    Catches explicit URLs and any repo whose name component is 'linux'
    (covers all mirrors: user/linux, org/linux, etc.).
    """
    if repo_url in _SKIP_URL_SET:
        return True
    name = repo_url.rstrip('/').split('/')[-1].replace('.git', '').lower()
    return name == 'linux'


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_exclusions(mapping_csv: str) -> Tuple[Set[str], Set[str], pd.DataFrame]:
    """
    Parse cve_fc_vcc_mapping.csv.

    Returns:
        fc_hashes    — all fixing-commit hashes (excluded from negative pool)
        vcc_hashes   — all VCC hashes (excluded from negative pool)
        per_repo_vcc — DataFrame[repo_url, vcc_count] for quota calculation
    """
    gt = pd.read_csv(mapping_csv)
    # vcc_hash column is a serialised Python list string — must use ast.literal_eval
    gt['vcc_list'] = gt['vcc_hash'].apply(
        lambda v: ast.literal_eval(v)
        if pd.notna(v) and str(v).startswith('[')
        else ([v] if pd.notna(v) else [])
    )
    fc_hashes = set(gt['fc_hash'].dropna())
    vcc_hashes = set(h for lst in gt['vcc_list'] for h in lst if h)

    per_repo_vcc = (
        gt.groupby('repo_url')['vcc_list']
        .apply(lambda x: len(set(h for lst in x for h in lst if h)))
        .reset_index()
    )
    per_repo_vcc.columns = ['repo_url', 'vcc_count']
    return fc_hashes, vcc_hashes, per_repo_vcc


def load_repo_fc_hashes(mapping_csv: str) -> Dict[str, Set[str]]:
    """Return {repo_url: set(fc_hashes)} for per-repo adjacent-commit exclusion."""
    gt = pd.read_csv(mapping_csv, usecols=['repo_url', 'fc_hash'])
    result: Dict[str, Set[str]] = {}
    for repo_url, group in gt.groupby('repo_url'):
        result[repo_url] = set(group['fc_hash'].dropna())
    return result


# ---------------------------------------------------------------------------
# Job assignment
# ---------------------------------------------------------------------------

def assign_repos_to_jobs(repo_urls: List[str], num_jobs: int) -> Dict[int, List[str]]:
    """
    Deterministically assign each repo to exactly one job using MD5.
    Whole-repo assignment so each job clones only its assigned repos —
    no clone contention between jobs.
    """
    assignment: Dict[int, List[str]] = {j: [] for j in range(num_jobs)}
    for url in repo_urls:
        job_id = int(hashlib.md5(url.encode()).hexdigest(), 16) % num_jobs
        assignment[job_id].append(url)
    return assignment


# ---------------------------------------------------------------------------
# Cloning (same pattern as function_extraction_v4.clone_or_get_repo)
# ---------------------------------------------------------------------------

def clone_or_get_repo(repo_url: str, cache_dir: str) -> Optional[str]:
    """
    Clone repo to cache_dir/{owner}__{name} or return existing local path.
    Full clone (no --filter) ensures all objects are present for git traversal.
    Validates existing clones; re-clones if corrupt.
    """
    owner = repo_url.rstrip('/').split('/')[-2]
    name = repo_url.rstrip('/').split('/')[-1].replace('.git', '')
    local_path = os.path.join(cache_dir, f"{owner}__{name}")

    if os.path.exists(local_path):
        try:
            repo = Repo(local_path)
            _ = repo.git_dir  # raises InvalidGitRepositoryError if corrupt
            logging.info(f"Using cached repo: {local_path}")
            try:
                repo.git.fetch('--all', '--quiet')
            except Exception as fe:
                logging.debug(f"fetch --all skipped: {fe}")
            return local_path
        except Exception:
            logging.warning(f"Corrupt/partial clone at {local_path} — re-cloning")
            shutil.rmtree(local_path, ignore_errors=True)

    logging.info(f"Cloning {repo_url} -> {local_path}")
    os.makedirs(cache_dir, exist_ok=True)
    try:
        Repo.clone_from(
            repo_url,
            local_path,
            multi_options=['--no-single-branch'],
        )
        return local_path
    except Exception as e:
        logging.error(f"Clone failed for {repo_url}: {e}")
        shutil.rmtree(local_path, ignore_errors=True)
        return None


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------

def time_stratified_sample(
    candidates: List[Tuple[str, object]],
    target_n: int,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Sample `target_n` commits matching the year distribution of the pool.
    McIntosh & Kamei (TSE 2018): temporal stratification avoids biased slices.
    candidates: list of (hash, author_date); returns DataFrame[hash, author_date].
    """
    df = pd.DataFrame(candidates, columns=['hash', 'author_date'])
    df['year'] = pd.to_datetime(df['author_date'], utc=True, errors='coerce').dt.year
    df = df.dropna(subset=['year'])
    if df.empty:
        return pd.DataFrame(columns=['hash', 'author_date'])

    year_fracs = df['year'].value_counts(normalize=True)
    samples = []
    for year, frac in year_fracs.items():
        n = max(1, round(frac * target_n))
        pool = df[df['year'] == year]
        samples.append(pool.sample(min(n, len(pool)), random_state=seed))

    result = pd.concat(samples).drop_duplicates('hash')
    return result.head(target_n)[['hash', 'author_date']]


def uniform_sample(
    candidates: List[Tuple[str, object]],
    target_n: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Uniform random sample (sensitivity baseline)."""
    df = pd.DataFrame(candidates, columns=['hash', 'author_date'])
    return df.sample(min(target_n, len(df)), random_state=seed)[['hash', 'author_date']]


# ---------------------------------------------------------------------------
# Per-repo processing
# ---------------------------------------------------------------------------

def process_repo(
    repo_url: str,
    repo_path: str,
    target_n: int,
    all_excluded: Set[str],
    repo_fc_hashes: Set[str],
    seed: int = 42,
) -> Tuple[List[dict], List[dict]]:
    """
    Traverse repo, exclude VCC/FC/adjacent commits, produce stratified + uniform samples.
    Returns (stratified_rows, uniform_rows) — lists of dicts[hash, repo_url, author_date, commit_type].
    """
    # Use git log directly — far faster than PyDriller traverse_commits() for large repos.
    # v4 never does full traversal either (only single=hash fetches).
    # --no-merges: exclude merge commits (same as PyDriller merge=False)
    # --first-parent: follow main-branch chain only (same as in_main_branch=True)
    # %H = full hash, %aI = author date in strict ISO 8601 with timezone
    all_commits: List[Tuple[str, str]] = []
    try:
        result = subprocess.run(
            ['git', 'log', '--format=%H %aI', '--no-merges', '--first-parent'],
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode != 0:
            logging.error(f"git log failed for {repo_url}: {result.stderr.strip()}")
            return [], []
        for line in result.stdout.splitlines():
            line = line.strip()
            if line:
                h, date_str = line.split(' ', 1)
                all_commits.append((h, date_str))
    except subprocess.TimeoutExpired:
        logging.error(f"git log timed out for {repo_url}")
        return [], []
    except Exception as e:
        logging.error(f"git log failed for {repo_url}: {e}")
        return [], []

    if not all_commits:
        logging.warning(f"No eligible commits in {repo_url}")
        return [], []

    # ±1 adjacent to each FC (positional in git log's reverse-chron order)
    hashes_ordered = [h for h, _ in all_commits]
    adjacent_excluded: Set[str] = set()
    hash_to_idx = {h: i for i, h in enumerate(hashes_ordered)}
    for fc_hash in repo_fc_hashes:
        idx = hash_to_idx.get(fc_hash)
        if idx is None:
            continue
        if idx > 0:
            adjacent_excluded.add(hashes_ordered[idx - 1])
        if idx < len(hashes_ordered) - 1:
            adjacent_excluded.add(hashes_ordered[idx + 1])

    full_excluded = all_excluded | adjacent_excluded
    candidates = [(h, d) for h, d in all_commits if h not in full_excluded]

    logging.info(
        f"{repo_url}: {len(all_commits)} commits, "
        f"{len(full_excluded & set(hashes_ordered))} excluded "
        f"({len(repo_fc_hashes)} FC + {len(adjacent_excluded)} adjacent), "
        f"{len(candidates)} candidates, target_n={target_n}"
    )

    if not candidates or target_n == 0:
        return [], []

    def _to_rows(df: pd.DataFrame) -> List[dict]:
        return [
            {'hash': r['hash'], 'repo_url': repo_url,
             'author_date': str(r['author_date']), 'commit_type': 'normal'}
            for _, r in df.iterrows()
        ]

    return _to_rows(time_stratified_sample(candidates, target_n, seed)), \
           _to_rows(uniform_sample(candidates, target_n, seed))


# ---------------------------------------------------------------------------
# Checkpoint + status helpers
# ---------------------------------------------------------------------------

def load_checkpoint(output_dir: str, job_id: int) -> Set[str]:
    path = os.path.join(output_dir, f'done_repos_job{job_id}.json')
    if os.path.exists(path):
        with open(path) as f:
            return set(json.load(f))
    return set()


def save_checkpoint(output_dir: str, job_id: int, done: Set[str],
                    lock: threading.Lock) -> None:
    path = os.path.join(output_dir, f'done_repos_job{job_id}.json')
    with lock:
        with open(path, 'w') as f:
            json.dump(sorted(done), f, indent=2)


def write_status(output_dir: str, job_id: int, total_repos: int,
                 done_count: int, failed_count: int,
                 total_strat: int, total_unif: int,
                 start_ts: float, lock: threading.Lock) -> None:
    """Write a JSON status file for external monitoring."""
    elapsed = time.time() - start_ts
    rate = done_count / elapsed if elapsed > 0 else 0
    remaining = (total_repos - done_count) / rate if rate > 0 else None
    status = {
        'job_id': job_id,
        'repos_total': total_repos,
        'repos_done': done_count,
        'repos_failed': failed_count,
        'repos_remaining': total_repos - done_count,
        'pct_complete': round(done_count / total_repos * 100, 1) if total_repos else 0,
        'commits_stratified': total_strat,
        'commits_uniform': total_unif,
        'elapsed_s': round(elapsed, 1),
        'rate_repos_per_min': round(rate * 60, 2),
        'eta_s': round(remaining, 0) if remaining is not None else None,
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
    }
    path = os.path.join(output_dir, f'status_job_{job_id}.json')
    with lock:
        with open(path, 'w') as f:
            json.dump(status, f, indent=2)


def append_rows(rows: List[dict], path: str, lock: threading.Lock) -> None:
    """Thread-safe CSV append; header written only on first write."""
    if not rows:
        return
    df = pd.DataFrame(rows, columns=OUTPUT_COLS)
    with lock:
        write_header = not os.path.exists(path)
        df.to_csv(path, mode='a', header=write_header, index=False)


# ---------------------------------------------------------------------------
# Worker function (called from ThreadPoolExecutor)
# ---------------------------------------------------------------------------

def _repo_worker(
    repo_url: str,
    vcc_count: int,
    ratio: int,
    seed: int,
    repo_cache: str,
    all_excluded: Set[str],
    repo_fc_map: Dict[str, Set[str]],
    delete_after: bool,
) -> Tuple[str, List[dict], List[dict], bool]:
    """
    Clone, traverse, sample one repo.
    Returns (repo_url, strat_rows, unif_rows, failed).
    Runs in a thread — must not write to shared files directly.
    """
    target_n = vcc_count * ratio
    repo_path = clone_or_get_repo(repo_url, repo_cache)
    if repo_path is None:
        return repo_url, [], [], True

    repo_fc_hashes = repo_fc_map.get(repo_url, set())
    try:
        strat_rows, unif_rows = process_repo(
            repo_url, repo_path, target_n, all_excluded, repo_fc_hashes, seed
        )
    except Exception as e:
        logging.error(f"process_repo failed for {repo_url}: {e}")
        strat_rows, unif_rows = [], []

    if delete_after and repo_path and os.path.exists(repo_path):
        logging.info(f"Deleting cached repo: {repo_path}")
        shutil.rmtree(repo_path, ignore_errors=True)

    return repo_url, strat_rows, unif_rows, False


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 1: Normal Commit Sampling for GNN binary classifier"
    )
    p.add_argument('--job-id', type=int, required=True,
                   help='This job index (0..num-jobs-1)')
    p.add_argument('--num-jobs', type=int, default=5)
    p.add_argument('--mapping-csv', default='data/processed/cve_fc_vcc_mapping.csv')
    p.add_argument('--output-dir', default='data/normal_commits')
    p.add_argument('--repo-cache', default='/tmp/repo_cache',
                   help='Directory for cloned repos (shared with function_extraction_v4)')
    p.add_argument('--log-dir', default='logs')
    p.add_argument('--ratio', type=int, default=RATIO,
                   help='Target normal:VCC ratio per repo (default: 5)')
    p.add_argument('--workers', type=int, default=4,
                   help='Parallel repo workers per job (default: 4)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--delete-after', action='store_true',
                   help='Delete cloned repo from cache after processing (saves disk space)')
    p.add_argument('--log-level', default='INFO',
                   choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    p.add_argument('--dry-run', action='store_true',
                   help='Print assignments and quotas without cloning')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    log_file = os.path.join(args.log_dir, f'normal_sampling_job{args.job_id}.log')

    old_factory = logging.getLogRecordFactory()

    def _record_factory(*a, **kw):
        record = old_factory(*a, **kw)
        record.job_id = args.job_id
        return record

    logging.setLogRecordFactory(_record_factory)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s [job-%(job_id)s] %(levelname)s %(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file)],
    )

    logging.info('=' * 60)
    logging.info(f'Normal Commit Sampling  job_id={args.job_id}/{args.num_jobs - 1}')
    logging.info(f'  mapping_csv  : {args.mapping_csv}')
    logging.info(f'  output_dir   : {args.output_dir}')
    logging.info(f'  repo_cache   : {args.repo_cache}')
    logging.info(f'  ratio        : 1:{args.ratio}')
    logging.info(f'  workers      : {args.workers}')
    logging.info(f'  delete_after : {args.delete_after}')
    logging.info(f'  seed         : {args.seed}')
    logging.info('=' * 60)

    # Load data
    fc_hashes, vcc_hashes, per_repo_vcc = load_exclusions(args.mapping_csv)
    repo_fc_map = load_repo_fc_hashes(args.mapping_csv)
    all_excluded = fc_hashes | vcc_hashes

    logging.info(
        f'Exclusions loaded: {len(fc_hashes)} FC, {len(vcc_hashes)} VCC hashes'
    )

    # Active repos: VCC > 0, not skipped (linux mirrors + explicit list)
    active_repos = sorted(
        r for r in per_repo_vcc.loc[per_repo_vcc['vcc_count'] > 0, 'repo_url']
        if not is_skipped(r)
    )
    skipped_linux = [
        r for r in per_repo_vcc['repo_url'] if is_skipped(r)
    ]
    if skipped_linux:
        logging.info(f'Skipped linux repos: {skipped_linux}')
    logging.info(f'Active repos (VCC > 0, not linux): {len(active_repos)}')

    assignment = assign_repos_to_jobs(active_repos, args.num_jobs)
    my_repos = assignment[args.job_id]
    vcc_lookup = per_repo_vcc.set_index('repo_url')['vcc_count']
    my_total_target = sum(int(vcc_lookup.get(r, 0)) * args.ratio for r in my_repos)

    logging.info(f'This job: {len(my_repos)} repos, target ~{my_total_target} commits')

    if args.dry_run:
        print(f'\nJob {args.job_id} — {len(my_repos)} repos, target ~{my_total_target}:')
        for r in sorted(my_repos):
            vc = int(vcc_lookup.get(r, 0))
            print(f'  {r}  vcc_count={vc}  target_n={vc * args.ratio}')
        return

    os.makedirs(args.output_dir, exist_ok=True)
    strat_out = os.path.join(args.output_dir, f'normal_commits_job_{args.job_id}.csv')
    unif_out = os.path.join(args.output_dir, f'normal_commits_uniform_job_{args.job_id}.csv')

    done_repos = load_checkpoint(args.output_dir, args.job_id)
    if done_repos:
        logging.info(f'Resuming: {len(done_repos)} repos already done')

    pending = [r for r in my_repos if r not in done_repos]
    logging.info(f'Pending: {len(pending)} repos to process with {args.workers} workers')

    # Shared state (protected by locks)
    write_lock = threading.Lock()
    checkpoint_lock = threading.Lock()
    status_lock = threading.Lock()
    counter_lock = threading.Lock()

    total_strat = 0
    total_unif = 0
    failed_repos: List[str] = []
    start_ts = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _repo_worker,
                repo_url,
                int(vcc_lookup.get(repo_url, 0)),
                args.ratio,
                args.seed,
                args.repo_cache,
                all_excluded,
                repo_fc_map,
                args.delete_after,
            ): repo_url
            for repo_url in pending
        }

        completed = 0
        for future in as_completed(futures):
            repo_url = futures[future]
            try:
                repo_url_ret, strat_rows, unif_rows, failed = future.result()
            except Exception as e:
                logging.error(f"Worker exception for {repo_url}: {e}")
                failed = True
                strat_rows, unif_rows = [], []
                repo_url_ret = repo_url

            if failed:
                with counter_lock:
                    failed_repos.append(repo_url_ret)
            else:
                append_rows(strat_rows, strat_out, write_lock)
                append_rows(unif_rows, unif_out, write_lock)

                with counter_lock:
                    total_strat += len(strat_rows)
                    total_unif += len(unif_rows)

            with counter_lock:
                done_repos.add(repo_url_ret)
                completed += 1
                _done = completed
                _strat = total_strat
                _unif = total_unif
                _failed = len(failed_repos)

            save_checkpoint(args.output_dir, args.job_id, done_repos, checkpoint_lock)
            write_status(
                args.output_dir, args.job_id,
                len(my_repos), len(done_repos) - len(done_repos - set(pending)) + len(done_repos & set(pending)),
                _failed, _strat, _unif, start_ts, status_lock,
            )

            logging.info(
                f'[{_done}/{len(pending)}] {repo_url_ret}  '
                f'+{len(strat_rows)} strat / +{len(unif_rows)} unif  '
                f'(totals: {_strat} / {_unif})  '
                f'{"FAILED" if failed else "OK"}'
            )

    # Final status flush
    write_status(
        args.output_dir, args.job_id,
        len(my_repos), len(done_repos), len(failed_repos),
        total_strat, total_unif, start_ts, status_lock,
    )

    logging.info('=' * 60)
    logging.info(f'Job {args.job_id} DONE')
    logging.info(f'  Stratified : {total_strat} rows -> {strat_out}')
    logging.info(f'  Uniform    : {total_unif} rows -> {unif_out}')
    logging.info(f'  Repos done : {len(done_repos)}/{len(my_repos)}')
    if failed_repos:
        logging.warning(f'  Failed repos ({len(failed_repos)}): {failed_repos}')
    logging.info('=' * 60)


if __name__ == '__main__':
    main()
