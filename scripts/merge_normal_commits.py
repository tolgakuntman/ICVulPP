#!/usr/bin/env python3
"""
merge_normal_commits.py — Merge per-job normal commit extraction outputs.

Reads per-job CSVs from DATA_FINAL/normals/main/ and produces merged files
ready to append to the production tables:

  normal_commits.csv              → reference only (sampled hashes)
  commit_info_normal.csv          → append to DATA_FINAL/graph_data/commit_info.csv
  file_info_normal.csv            → append to DATA_FINAL/v4/file_info_v4_merged.csv
  function_info_normal.csv        → append to DATA_FINAL/v4/function_info_v4_merged.csv
  ownership_normal.csv            → append to DATA_FINAL/graph_data/ownership_window.csv

Usage:
  python scripts/merge_normal_commits.py
  python scripts/merge_normal_commits.py --append   # also append to production tables
"""

# Anchor CWD to project root so all 'DATA_FINAL/...' relative paths resolve consistently.
import os as _os
from pathlib import Path as _Path
_os.chdir(_Path(__file__).resolve().parents[1])

import argparse
import os
import pandas as pd

PROD = {
    'commits':   'DATA_FINAL/graph_data/commit_info.csv',
    'files':     'DATA_FINAL/v4/file_info_v4_merged.csv',
    'functions': 'DATA_FINAL/v4/function_info_v4_merged.csv',
    'ownership': 'DATA_FINAL/graph_data/ownership_window.csv',
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--output-dir', default='DATA_FINAL/normals/main')
    p.add_argument('--num-jobs', type=int, default=5)
    p.add_argument('--append', action='store_true',
                   help='Also append merged rows to production tables')
    return p.parse_args()


def merge(output_dir: str, pattern: str, num_jobs: int, dedup_col: str = 'hash') -> pd.DataFrame:
    frames = []
    for j in range(num_jobs):
        path = os.path.join(output_dir, pattern.format(j))
        if os.path.exists(path):
            df = pd.read_csv(path, low_memory=False)
            frames.append(df)
            print(f'  {path}: {len(df):,} rows')
        else:
            print(f'  {path}: MISSING')
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    before = len(merged)
    if dedup_col and dedup_col in merged.columns:
        merged = merged.drop_duplicates(dedup_col)
    after = len(merged)
    if before != after:
        print(f'  Deduped on {dedup_col!r}: {before:,} → {after:,} rows')
    return merged


def main():
    args = parse_args()
    od = args.output_dir

    tasks = [
        ('Sampled hashes (stratified)',  'normal_commits_job_{}.csv',          'normal_commits.csv',         'hash'),
        ('Sampled hashes (uniform)',     'normal_commits_uniform_job_{}.csv',   'normal_commits_uniform.csv', 'hash'),
        ('Commit features',              'commit_info_normal_job_{}.csv',       'commit_info_normal.csv',     'hash'),
        ('File features',                'file_info_normal_job_{}.csv',         'file_info_normal.csv',       None),
        ('Function features',            'function_info_normal_job_{}.csv',     'function_info_normal.csv',   None),
        ('Ownership windows',            'ownership_normal_job_{}.csv',         'ownership_normal.csv',       None),
    ]

    results = {}
    for label, pattern, out_name, dedup_col in tasks:
        print(f'\n{label}:')
        df = merge(od, pattern, args.num_jobs, dedup_col)
        if df.empty:
            print(f'  (empty — skipping)')
            continue
        out_path = os.path.join(od, out_name)
        df.to_csv(out_path, index=False)
        print(f'  → {out_path} ({len(df):,} rows)')
        results[out_name] = df

    # Summary
    print('\n=== Summary ===')
    ci = results.get('commit_info_normal.csv')
    fi = results.get('file_info_normal.csv')
    fu = results.get('function_info_normal.csv')
    ow = results.get('ownership_normal.csv')
    if ci is not None:
        print(f'  Normal commits : {len(ci):,}')
        print(f'  Repos covered  : {ci["repo_url"].nunique():,}')
    if fi is not None:
        print(f'  File rows      : {len(fi):,}')
    if fu is not None:
        print(f'  Function rows  : {len(fu):,}')
        print(f'  Change types   : {fu["function_change_type"].value_counts().to_dict()}')
    if ow is not None:
        print(f'  Ownership rows : {len(ow):,}')

    if not args.append:
        print('\nDone. To append to production tables, re-run with --append.')
        return

    # Append to production tables
    print('\n=== Appending to production tables ===')
    append_tasks = [
        ('commit_info_normal.csv',   PROD['commits'],   'hash'),
        ('file_info_normal.csv',     PROD['files'],     None),
        ('function_info_normal.csv', PROD['functions'], None),
        ('ownership_normal.csv',     PROD['ownership'], None),
    ]
    for src_name, prod_path, dedup_col in append_tasks:
        df = results.get(src_name)
        if df is None or df.empty:
            print(f'  SKIP {src_name} (empty)')
            continue
        if not os.path.exists(prod_path):
            print(f'  WARNING: production table not found: {prod_path}')
            continue
        # Check for duplicates against existing
        existing = pd.read_csv(prod_path, usecols=[dedup_col] if dedup_col else None,
                               low_memory=False)
        if dedup_col and dedup_col in existing.columns:
            existing_keys = set(existing[dedup_col])
            new_rows = df[~df[dedup_col].isin(existing_keys)]
            print(f'  {src_name}: {len(new_rows):,} new rows (skipping {len(df) - len(new_rows):,} duplicates)')
            df = new_rows
        if df.empty:
            print(f'  {src_name}: nothing new to append')
            continue
        df.to_csv(prod_path, mode='a', header=False, index=False)
        print(f'  Appended {len(df):,} rows → {prod_path}')


if __name__ == '__main__':
    main()
