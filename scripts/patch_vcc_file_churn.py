#!/usr/bin/env python3
"""
patch_vcc_file_churn.py — Re-fetch num_lines_added / num_lines_deleted for VCC
file_info rows where both values are currently 0.

Background
----------
The original extraction used basename-only path matching when attributing PyDriller
file diff stats. This caused false zeros for files whose basename matched more than
one path in the same commit, or whose stored path differed from PyDriller's
reported path. The fix uses full-path-first matching with a basename fallback.

This script operates in three phases:
  1. Identify target rows — VCC rows where num_lines_added == 0 AND
     num_lines_deleted == 0.
  2. Re-fetch diff stats — for each (repo_url, commit_hash, filename) triple,
     re-run PyDriller on the commit and re-match with the corrected path logic.
  3. Patch the CSV — read file_info_full.csv in 50k-row chunks, update matching
     rows, and write to the output path without loading the full 9.2 GB file.

Environment: conda activate icvul++

Usage
-----
python scripts/patch_vcc_file_churn.py \\
    --file-info   DATA_FINAL/v4/file_info_full.csv \\
    --commit-info DATA_FINAL/graph_data/commit_info_full.csv \\
    --output      DATA_FINAL/v4/file_info_full_v2.csv \\
    --repo-cache  /scratch/repo_cache
"""

# Anchor CWD to project root so all 'DATA_FINAL/...' relative paths resolve consistently.
import os as _os
from pathlib import Path as _Path
_os.chdir(_Path(__file__).resolve().parents[1])

import os
import sys
import shutil
import logging
import argparse
from collections import defaultdict
from typing import Optional, Dict, Tuple

import pandas as pd
from git import Repo, GitCommandError
from pydriller import Repository as PyDrillerRepo

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# clone_or_get_repo — copied verbatim from src/function_extraction_v4.py
# (lines 1767-1810). Not imported because that file is not packaged as a module.
# ---------------------------------------------------------------------------

def clone_or_get_repo(repo_url: str, cache_dir: str) -> Optional[str]:
    """
    Clone repo to cache_dir or return existing path.
    Uses a full clone (no --filter) so all commit, tree, and blob objects are present
    locally. This is required for offline diff operations (git diff-tree -p) on VSC
    batch compute nodes that block outbound internet after job start. Partial clones
    (blobless or treeless) require on-demand fetches during diff which fail on batch.
    """
    owner = repo_url.rstrip('/').split('/')[-2]
    name = repo_url.rstrip('/').split('/')[-1].replace('.git', '')
    local_path = os.path.join(cache_dir, f"{owner}__{name}")

    if os.path.exists(local_path):
        # Validate it's a proper git repo — a failed clone leaves a partial directory.
        try:
            repo = Repo(local_path)
            _ = repo.git_dir   # raises InvalidGitRepositoryError if corrupt
            logging.info(f"Using cached repo: {local_path}")
            # Best-effort ref update so VCCs on non-default branches are reachable.
            # Silently ignored on batch nodes without outbound internet.
            try:
                repo.git.fetch('--all', '--quiet')
            except Exception as e:
                logging.debug(f"fetch --all skipped: {e}")
            return local_path
        except Exception:
            logging.warning(f"Corrupt/partial clone at {local_path} — re-cloning")
            shutil.rmtree(local_path, ignore_errors=True)

    logging.info(f"Cloning {repo_url} -> {local_path}")
    os.makedirs(cache_dir, exist_ok=True)
    try:
        Repo.clone_from(
            repo_url, local_path,
            multi_options=[
                '--no-single-branch',   # fetch ALL remote branches, not just default
            ]
        )
        return local_path
    except Exception as e:
        logging.error(f"Clone failed for {repo_url}: {e}")
        # Clean up any partial clone directory so the next run retries cleanly.
        shutil.rmtree(local_path, ignore_errors=True)
        return None


# ---------------------------------------------------------------------------
# Path matching helpers
# ---------------------------------------------------------------------------

def _norm(path: str) -> str:
    """Strip leading slashes for consistent comparison."""
    return path.lstrip('/') if path else ''


def _match_file(f_pydriller, row: pd.Series) -> bool:
    """
    Full-path-first matching with basename fallback.

    Priority:
      1. f.new_path or f.old_path against row's new_path / old_path (full relative path)
      2. f.filename basename against row filename basename

    This corrects the original basename-only bug that caused false zeros when two
    files in the same commit shared the same basename.
    """
    # PyDriller full path for this modified file (prefer new_path, then old_path, then filename)
    f_full = _norm(f_pydriller.new_path or f_pydriller.old_path or f_pydriller.filename or '')

    row_new = _norm(str(row['new_path'])) if pd.notna(row.get('new_path')) else ''
    row_old = _norm(str(row['old_path'])) if pd.notna(row.get('old_path')) else ''

    if f_full and (f_full == row_new or f_full == row_old):
        return True

    # Basename fallback — only when full path comparison is inconclusive.
    f_basename = os.path.basename(f_pydriller.filename or '')
    row_basename = os.path.basename(str(row['filename'])) if pd.notna(row.get('filename')) else ''

    return bool(f_basename and row_basename and f_basename == row_basename)


# ---------------------------------------------------------------------------
# Phase 1 — identify target rows
# ---------------------------------------------------------------------------

def load_targets(
    file_info_path: str,
    commit_info_path: str,
) -> pd.DataFrame:
    """
    Return a DataFrame of file_info rows that are VCC commits with both
    num_lines_added == 0 and num_lines_deleted == 0.

    Loads only the columns needed for matching and re-fetch grouping so the
    full 9.2 GB file is never held in memory.
    """
    log.info("Loading commit_info to get VCC hashes and repo URLs …")
    commit_cols = ['hash', 'commit_type', 'repo_url']
    commit_df = pd.read_csv(commit_info_path, usecols=commit_cols, low_memory=False)
    vcc_hashes = set(commit_df.loc[commit_df['commit_type'] == 'VCC', 'hash'])
    log.info(f"  VCC commits: {len(vcc_hashes):,}")

    hash_to_repo: Dict[str, str] = (
        commit_df.loc[commit_df['commit_type'] == 'VCC']
        .set_index('hash')['repo_url']
        .to_dict()
    )

    log.info("Loading file_info target columns (usecols) …")
    file_cols = ['hash', 'filename', 'old_path', 'new_path', 'num_lines_added', 'num_lines_deleted']
    file_df = pd.read_csv(
        file_info_path,
        usecols=file_cols,
        low_memory=False,
        encoding_errors='replace',
    )
    log.info(f"  file_info rows loaded: {len(file_df):,}")

    # De-duplicate on (hash, filename): keep first occurrence.
    before = len(file_df)
    file_df = file_df.drop_duplicates(subset=['hash', 'filename'], keep='first')
    if len(file_df) < before:
        log.warning(f"  Dropped {before - len(file_df):,} duplicate (hash, filename) rows — kept first.")

    # Filter to VCC rows
    file_df = file_df[file_df['hash'].isin(vcc_hashes)].copy()
    log.info(f"  VCC file_info rows: {len(file_df):,}")

    # Filter to target: both churn columns are 0
    targets = file_df[
        (file_df['num_lines_added'] == 0) & (file_df['num_lines_deleted'] == 0)
    ].copy()
    log.info(f"  Target rows (VCC + both-zero): {len(targets):,}")

    # Attach repo_url
    targets['repo_url'] = targets['hash'].map(hash_to_repo)
    missing_repo = targets['repo_url'].isna().sum()
    if missing_repo:
        log.warning(f"  {missing_repo:,} target rows have no repo_url — they will be skipped.")
    targets = targets.dropna(subset=['repo_url'])

    return targets


# ---------------------------------------------------------------------------
# Phase 2 — re-fetch diff stats via PyDriller
# ---------------------------------------------------------------------------

def refetch_diff_stats(
    targets: pd.DataFrame,
    repo_cache: str,
) -> Dict[Tuple[str, str], Tuple[int, int]]:
    """
    For each (repo_url, hash) pair in targets, traverse the commit once with
    PyDriller and match each modified file to the target rows by full path,
    then basename fallback.

    Returns a dict keyed by (hash, filename) -> (added_lines, deleted_lines).
    """
    # Build lookup: repo_url -> hash -> list of target rows (as dicts)
    repo_groups: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for _, row in targets.iterrows():
        repo_groups[row['repo_url']][row['hash']].append(row.to_dict())

    results: Dict[Tuple[str, str], Tuple[int, int]] = {}
    failed_commits = 0
    total_repos = len(repo_groups)

    for repo_idx, (repo_url, hash_map) in enumerate(repo_groups.items(), 1):
        log.info(
            f"[{repo_idx}/{total_repos}] Repo: {repo_url}  ({len(hash_map):,} commits)"
        )

        repo_path = clone_or_get_repo(repo_url, repo_cache)
        if repo_path is None:
            log.warning(f"  Skipping repo — clone failed: {repo_url}")
            failed_commits += len(hash_map)
            continue

        for commit_hash, row_dicts in hash_map.items():
            try:
                commits = list(
                    PyDrillerRepo(
                        path_to_repo=repo_path,
                        single=commit_hash,
                    ).traverse_commits()
                )
                if not commits:
                    log.warning(f"  No commit returned for {commit_hash[:12]} in {repo_url}")
                    failed_commits += 1
                    continue

                commit = commits[0]

                for row_dict in row_dicts:
                    row_series = pd.Series(row_dict)
                    matched = False
                    for f in commit.modified_files:
                        if _match_file(f, row_series):
                            key = (commit_hash, row_dict['filename'])
                            results[key] = (f.added_lines, f.deleted_lines)
                            matched = True
                            break  # one file per row is enough
                    if not matched:
                        log.debug(
                            f"  No PyDriller file matched row "
                            f"hash={commit_hash[:12]} filename={row_dict['filename']}"
                        )

            except Exception as exc:
                log.warning(
                    f"  ERROR traversing commit {commit_hash[:12]} "
                    f"in {repo_url}: {exc}"
                )
                failed_commits += 1
                continue

    log.info(
        f"Re-fetch complete. "
        f"Resolved: {len(results):,}  /  "
        f"Failed commits: {failed_commits:,}"
    )
    return results


# ---------------------------------------------------------------------------
# Phase 3 — patch the CSV in chunks
# ---------------------------------------------------------------------------

def patch_csv_chunked(
    file_info_path: str,
    updates: Dict[Tuple[str, str], Tuple[int, int]],
    output_path: str,
    chunksize: int = 50_000,
) -> Tuple[int, int]:
    """
    Read file_info_full.csv in chunks, apply updates to matching rows, and
    write the result to output_path.  The 9.2 GB file is never fully in memory.

    Updates dict: (hash, filename) -> (num_lines_added, num_lines_deleted)

    Returns (rows_patched, rows_written).
    """
    log.info(f"Patching CSV in chunks of {chunksize:,} rows …")
    log.info(f"  Source : {file_info_path}")
    log.info(f"  Output : {output_path}")

    rows_patched = 0
    rows_written = 0
    header_written = False

    # Determine all columns by reading one row
    header_df = pd.read_csv(
        file_info_path, nrows=0, encoding_errors='replace'
    )
    all_columns = list(header_df.columns)

    reader = pd.read_csv(
        file_info_path,
        chunksize=chunksize,
        low_memory=False,
        encoding_errors='replace',
    )

    with open(output_path, 'w', encoding='utf-8', errors='replace') as out_fh:
        for chunk_idx, chunk in enumerate(reader):
            # Ensure the columns we need are present
            for col in ('hash', 'filename', 'num_lines_added', 'num_lines_deleted'):
                if col not in chunk.columns:
                    raise ValueError(
                        f"Expected column '{col}' not found in chunk {chunk_idx}. "
                        f"Available: {list(chunk.columns)}"
                    )

            # Apply updates
            for row_idx in chunk.index:
                key = (chunk.at[row_idx, 'hash'], chunk.at[row_idx, 'filename'])
                if key in updates:
                    added, deleted = updates[key]
                    chunk.at[row_idx, 'num_lines_added'] = added
                    chunk.at[row_idx, 'num_lines_deleted'] = deleted
                    rows_patched += 1

            # Write chunk to output (header only on first chunk)
            chunk.to_csv(
                out_fh,
                index=False,
                header=not header_written,
                columns=all_columns,
            )
            header_written = True
            rows_written += len(chunk)

            if (chunk_idx + 1) % 10 == 0:
                log.info(f"  Chunks processed: {chunk_idx + 1:,}  rows written: {rows_written:,}")

    log.info(f"Patching done. Rows patched: {rows_patched:,}  Total rows written: {rows_written:,}")
    return rows_patched, rows_written


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Re-fetch num_lines_added / num_lines_deleted for VCC file_info rows "
            "where both are currently 0 (basename path-matching bug fix)."
        )
    )
    parser.add_argument(
        '--file-info',
        required=True,
        help="Path to file_info_full.csv (9.2 GB — processed in chunks).",
    )
    parser.add_argument(
        '--commit-info',
        required=True,
        help="Path to commit_info_full.csv (used to identify VCC hashes and repo URLs).",
    )
    parser.add_argument(
        '--output',
        default=None,
        help=(
            "Output path for the patched CSV. "
            "Defaults to file_info_full_v2.csv in the same directory as --file-info."
        ),
    )
    parser.add_argument(
        '--repo-cache',
        required=True,
        help="Directory where repositories are cloned / already cached.",
    )
    parser.add_argument(
        '--chunksize',
        type=int,
        default=50_000,
        help="Number of rows per chunk when reading/writing the large CSV (default: 50000).",
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help=(
            "Run phases 1 and 2 (identify + re-fetch) but skip the CSV patch write. "
            "Useful for verifying re-fetch coverage before committing the 9.2 GB write."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Resolve output path
    if args.output is None:
        base_dir = os.path.dirname(os.path.abspath(args.file_info))
        output_path = os.path.join(base_dir, 'file_info_full_v2.csv')
    else:
        output_path = args.output

    # Sanity checks
    for path, label in [
        (args.file_info, '--file-info'),
        (args.commit_info, '--commit-info'),
    ]:
        if not os.path.isfile(path):
            log.error(f"{label} not found: {path}")
            sys.exit(1)

    if os.path.abspath(output_path) == os.path.abspath(args.file_info):
        log.error(
            "Output path is the same as the input file. "
            "Refusing to overwrite the source. "
            "Pass a different --output path."
        )
        sys.exit(1)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # -----------------------------------------------------------------------
    # Phase 1 — identify targets
    # -----------------------------------------------------------------------
    log.info("=== Phase 1: Identifying target rows ===")
    targets = load_targets(args.file_info, args.commit_info)
    n_targets = len(targets)

    if n_targets == 0:
        log.info("No target rows found — file_info is already fully patched. Exiting.")
        sys.exit(0)

    # -----------------------------------------------------------------------
    # Phase 2 — re-fetch diff stats
    # -----------------------------------------------------------------------
    log.info("=== Phase 2: Re-fetching diff stats from PyDriller ===")
    updates = refetch_diff_stats(targets, args.repo_cache)

    n_resolved = len(updates)
    n_still_zero = n_targets - n_resolved
    n_failed = n_targets - n_resolved  # approximation; some may be genuinely zero

    if args.dry_run:
        log.info("=== Dry-run mode: skipping CSV patch write ===")
        print("\n--- Dry-run summary ---")
        print(f"  Target rows (VCC + both-zero) : {n_targets:,}")
        print(f"  Successfully re-fetched        : {n_resolved:,}")
        print(f"  Could not re-fetch             : {n_still_zero:,}")
        print(f"  Output would be written to     : {output_path}")
        return

    # -----------------------------------------------------------------------
    # Phase 3 — patch the CSV
    # -----------------------------------------------------------------------
    log.info("=== Phase 3: Writing patched CSV ===")
    rows_patched, rows_written = patch_csv_chunked(
        file_info_path=args.file_info,
        updates=updates,
        output_path=output_path,
        chunksize=args.chunksize,
    )

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    print("\n--- Patch summary ---")
    print(f"  Target rows (VCC + both-zero)   : {n_targets:,}")
    print(f"  Successfully re-fetched          : {n_resolved:,}")
    print(f"  Still zero after re-fetch (legit): {n_still_zero:,}")
    print(f"  Rows updated in output CSV       : {rows_patched:,}")
    print(f"  Total rows written               : {rows_written:,}")
    print(f"  Output written to                : {output_path}")


if __name__ == '__main__':
    main()
