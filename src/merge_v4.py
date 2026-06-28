#!/usr/bin/env python3
"""
Merge all v4 chunk CSVs into three final files:
  DATA_FINAL/v4/file_info_v4_merged.csv
  DATA_FINAL/v4/function_info_v4_merged.csv
  DATA_FINAL/v4/hunk_info_v4_merged.csv

Usage:
  python src/merge_v4.py [--output-dir DATA_FINAL/v4]
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import pandas as pd

DEFAULT_OUTPUT_DIR = str(Path(__file__).resolve().parents[1] / "DATA_FINAL" / "v4")

def merge_chunks(output_dir: str, dry_run: bool = False):
    types = ['file_info', 'function_info', 'hunk_info']
    dedup_keys = {
        'file_info':     ['hash', 'filename'],
        'function_info': ['hash', 'filename', 'name', 'before_change'],
        'hunk_info':     ['hash', 'filename', 'name', 'before_change'],
    }

    results = {}
    for t in types:
        pattern = os.path.join(output_dir, f'{t}_v4_chunk*.csv')
        files = sorted(glob.glob(pattern))
        if not files:
            print(f'  [{t}] No chunk files found — skipping.')
            results[t] = 0
            continue

        dfs = []
        for f in files:
            try:
                df = pd.read_csv(f)
                dfs.append(df)
                print(f'  [{t}] {os.path.basename(f)}: {len(df)} rows')
            except Exception as e:
                print(f'  [{t}] WARNING: could not read {f}: {e}')

        if not dfs:
            results[t] = 0
            continue

        merged = pd.concat(dfs, ignore_index=True)
        before = len(merged)
        keys = dedup_keys[t]
        existing_keys = [k for k in keys if k in merged.columns]
        if existing_keys:
            merged = merged.drop_duplicates(subset=existing_keys)
        after = len(merged)

        out_path = os.path.join(output_dir, f'{t}_v4_merged.csv')
        print(f'  [{t}] {before} rows → {after} after dedup → {out_path}')
        if not dry_run:
            merged.to_csv(out_path, index=False)

        results[t] = after

    print()
    print('=== Merge complete ===')
    for t, n in results.items():
        print(f'  {t}_v4_merged.csv : {n} rows')
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    merge_chunks(args.output_dir, dry_run=args.dry_run)
