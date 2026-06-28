#!/usr/bin/env python3
"""
Retry extraction for 201 FC commits that had C/C++ changes in the old
dataset but are missing from function_info_v2_merged.csv.

These are all FC commits from partially-covered repos where the v2
extraction silently failed for specific commits (likely: large diffs,
unusual git history, or chunk-assignment edge cases in the original run).

Strategy:
  For each affected repo, re-run function_extraction_v2.process_fc_commit
  targeting ONLY the missing FC hashes, then run process_vcc_commit for
  each corresponding VCC. Append + deduplicate into the merged CSVs.

Usage:
  python src/retry_missing_commits.py                  # all repos
  python src/retry_missing_commits.py --repo-url URL   # single repo
  python src/retry_missing_commits.py --dry-run        # no writes
"""

import os
import sys
import logging
import argparse
import ast
from pathlib import Path
from typing import List, Dict, Tuple

import pandas as pd
from git import Repo

sys.path.insert(0, str(Path(__file__).parent))
from function_extraction_v2 import (
    clone_or_get_repo, process_fc_commit, process_vcc_commit,
    FunctionRecord, HunkRecord, FileRecord,
)

BASE      = Path(__file__).parent.parent
DATA      = BASE / "DATA_FINAL"
DATA_V2   = DATA / "normals"
PROCESSED = DATA / "processed"

RETRY_CSV  = DATA_V2 / "retry_commits.csv"
FN_OUT     = DATA_V2 / "function_info_v2_merged.csv"
FI_OUT     = DATA_V2 / "file_info_v2_merged.csv"
HU_OUT     = DATA_V2 / "hunk_info_v2_merged.csv"
REPO_CACHE = DATA / "repo_cache"

FN_DEDUP   = ['hash', 'name', 'filename', 'before_change']
HU_DEDUP   = ['hash', 'name', 'filename', 'before_change']
FI_DEDUP   = ['hash', 'filename']


def load_cve_mapping() -> Dict[str, List[str]]:
    """Returns {fc_hash: [vcc_hash, ...]}"""
    cve = pd.read_csv(PROCESSED / "cve_fc_vcc_mapping.csv")
    mapping: Dict[str, List[str]] = {}
    for _, row in cve.iterrows():
        fc = row['fc_hash']
        if not isinstance(fc, str) or len(fc) != 40:
            continue
        try:
            vccs = ast.literal_eval(row['vcc_hash'])
        except Exception:
            vccs = []
        if isinstance(vccs, list):
            mapping.setdefault(fc, []).extend(
                v for v in vccs if isinstance(v, str) and len(v) == 40
            )
    return mapping


def process_repo_retry(
    repo_url: str,
    missing_fc_hashes: List[str],
    fc_to_vccs: Dict[str, List[str]],
    repo_cache: str,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """
    Re-process specific FC hashes for a repo and their linked VCC commits.
    Returns (file_records, function_records, hunk_records) as dicts.
    """
    all_files, all_funcs, all_hunks = [], [], []

    repo_path = clone_or_get_repo(repo_url, repo_cache)
    if not repo_path:
        logging.warning(f"  Cannot clone {repo_url}")
        return all_files, all_funcs, all_hunks

    try:
        repo = Repo(repo_path)
    except Exception as e:
        logging.error(f"  Cannot open repo: {e}")
        return all_files, all_funcs, all_hunks

    for fc_hash in missing_fc_hashes:
        logging.info(f"  FC {fc_hash[:8]}...")
        try:
            fi, fn, hu = process_fc_commit(fc_hash, repo_path)
        except Exception as e:
            logging.warning(f"    FC failed: {e}")
            continue

        all_files.extend([vars(r) for r in fi])
        all_funcs.extend([vars(r) for r in fn])
        all_hunks.extend([vars(r) for r in hu])

        logging.info(f"    FC → {len(fi)} files, {len(fn)} fns, {len(hu)} hunks")

        # Process VCC commits linked to this FC
        vccs = fc_to_vccs.get(fc_hash, [])
        for vcc_hash in vccs:
            try:
                vfi, vfn, vhu = process_vcc_commit(
                    vcc_hash, fn, hu, fi, repo
                )
            except Exception as e:
                logging.warning(f"    VCC {vcc_hash[:8]} failed: {e}")
                continue
            all_files.extend([vars(r) for r in vfi])
            all_funcs.extend([vars(r) for r in vfn])
            all_hunks.extend([vars(r) for r in vhu])
            logging.info(f"    VCC {vcc_hash[:8]} → {len(vfi)} files, {len(vfn)} fns, {len(vhu)} hunks")

    return all_files, all_funcs, all_hunks


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--retry-csv", default=str(RETRY_CSV))
    p.add_argument("--repo-url", default=None, help="Process only this repo")
    p.add_argument("--repo-cache", default=str(REPO_CACHE))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main():
    args = parse_args()
    (DATA / "logs").mkdir(parents=True, exist_ok=True)
    DATA_V2.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [retry] %(levelname)s  %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(
                str(DATA / "logs" / "extraction_retry.log"), mode='a'
            ),
        ]
    )

    retry_df = pd.read_csv(args.retry_csv)
    if args.repo_url:
        retry_df = retry_df[retry_df['repo_url'] == args.repo_url]
    logging.info(f"Retry: {len(retry_df)} FC commits across {retry_df['repo_url'].nunique()} repos")

    fc_to_vccs = load_cve_mapping()
    os.makedirs(args.repo_cache, exist_ok=True)

    all_new_files, all_new_funcs, all_new_hunks = [], [], []

    for repo_url, grp in retry_df.groupby('repo_url'):
        missing_fcs = grp['hash'].tolist()
        logging.info(f"Repo: {repo_url.split('/')[-1]} ({len(missing_fcs)} FC hashes)")
        fi, fn, hu = process_repo_retry(repo_url, missing_fcs, fc_to_vccs, args.repo_cache)
        all_new_files.extend(fi)
        all_new_funcs.extend(fn)
        all_new_hunks.extend(hu)

    logging.info(f"\nTotal new: {len(all_new_files)} files, {len(all_new_funcs)} fns, {len(all_new_hunks)} hunks")

    if args.dry_run or (not all_new_funcs and not all_new_files and not all_new_hunks):
        logging.info("Nothing to write." if not all_new_files else "DRY RUN — not writing.")
        return

    # Merge + dedup
    def merge_and_save(existing_path, new_rows, dedup_keys, label):
        if not new_rows:
            return
        existing = pd.read_csv(existing_path)
        new_df = pd.DataFrame(new_rows)
        for col in existing.columns:
            if col not in new_df.columns:
                new_df[col] = None
        new_df = new_df[[c for c in existing.columns if c in new_df.columns]]
        combined = pd.concat([existing, new_df], ignore_index=True)
        before = len(combined)
        combined = combined.drop_duplicates(subset=dedup_keys, keep='first')
        after = len(combined)
        combined.to_csv(existing_path, index=False)
        logging.info(f"{label}: {len(existing)} → {after} (+{after - len(existing)}, deduped {before - after})")

    merge_and_save(FI_OUT, all_new_files, FI_DEDUP, "file_info")
    merge_and_save(FN_OUT, all_new_funcs, FN_DEDUP, "function_info")
    merge_and_save(HU_OUT, all_new_hunks, HU_DEDUP, "hunk_info")


if __name__ == "__main__":
    main()
