#!/usr/bin/env python3
"""
Gap-fill extraction for v4_fixed: re-runs the v4 pipeline for FC hashes
that are present in v2 but missing from v4_fixed.

Reads:  data_new/gapfill_missing_fcs.csv   (repo_url, fc_hash)
        data/processed/cve_fc_vcc_mapping.csv  (for VCC lookup)
Writes: appends new rows into data_new/processed_v4_fixed/*_merged.csv
        deduplicating on (hash, name, filename, before_change) for funcs/hunks
        and (hash, filename) for files.

Usage:
    python src/gapfill_v4.py [--workers N] [--repo-cache DIR] [--dry-run]
"""

import ast
import logging
import os
import sys
import argparse
from dataclasses import asdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from function_extraction_v4 import (
    clone_or_get_repo,
    run_repo,
    append_repo_outputs,
    FUNC_EXTRA_COLS,
    HUNK_EXTRA_COLS,
    function_columns,
    file_columns,
)

BASE        = Path(__file__).parent.parent
DATA        = BASE / 'DATA_FINAL'
GAPFILL_CSV = DATA / 'v4' / 'gapfill_missing_fcs.csv'
GT_CSV      = DATA / 'processed' / 'cve_fc_vcc_mapping.csv'
OUT_DIR     = DATA / 'v4'
GAPFILL_OUT = DATA / 'v4' / 'gapfill'

FN_MERGED   = OUT_DIR / 'function_info_v4_merged.csv'
FI_MERGED   = OUT_DIR / 'file_info_v4_merged.csv'
HU_MERGED   = OUT_DIR / 'hunk_info_v4_merged.csv'

FN_DEDUP = ['hash', 'name', 'filename', 'before_change']
FI_DEDUP = ['hash', 'filename']
HU_DEDUP = ['hash', 'name', 'filename', 'before_change']

SKIP_REPOS = {
    'https://github.com/torvalds/linux',
    'https://github.com/gregkh/linux',
    'https://github.com/mjg59/linux',
    'https://github.com/ruscur/linux',
}


def parse_vcc(val):
    if pd.isna(val):
        return []
    s = str(val).strip()
    if s.startswith('['):
        try:
            return ast.literal_eval(s)
        except Exception:
            return []
    return [s] if s else []


def load_pairs() -> pd.DataFrame:
    """Load gapfill FCs and join with ground truth to get VCC hashes."""
    gapfill = pd.read_csv(GAPFILL_CSV)
    gt = pd.read_csv(GT_CSV, usecols=['repo_url', 'fc_hash', 'vcc_hash'])
    gt['vcc_hashes'] = gt['vcc_hash'].apply(parse_vcc)

    # Build fc_hash -> vcc_hashes map from ground truth
    fc_vcc_map = (
        gt.groupby('fc_hash')['vcc_hashes']
        .apply(lambda s: list({h for lst in s for h in lst}))
        .to_dict()
    )

    gapfill['vcc_hashes'] = gapfill['fc_hash'].map(fc_vcc_map).apply(
        lambda x: x if isinstance(x, list) else []
    )

    gapfill = gapfill[~gapfill['repo_url'].isin(SKIP_REPOS)]
    return gapfill


def deduplicate_and_append(new_funcs, new_files, new_hunks, dry_run: bool):
    """Append new records to merged CSVs, deduplicating against existing rows."""
    func_cols = function_columns + FUNC_EXTRA_COLS
    hunk_cols = function_columns + HUNK_EXTRA_COLS

    def _merge(new_records, cols, path, dedup_keys):
        if not new_records:
            logging.info(f"  No new records for {path.name}")
            return 0
        new_df = pd.DataFrame(new_records).reindex(columns=cols, fill_value='')
        if path.exists():
            existing = pd.read_csv(path, dtype=str)
            combined = pd.concat([existing, new_df], ignore_index=True)
            before = len(combined)
            combined = combined.drop_duplicates(subset=dedup_keys, keep='first')
            added = len(combined) - len(existing)
            logging.info(f"  {path.name}: {len(existing)} existing + "
                         f"{len(new_df)} new → {added} net additions "
                         f"({before - len(combined)} dupes dropped)")
        else:
            combined = new_df
            added = len(new_df)
            logging.info(f"  {path.name}: writing {added} new rows (no existing file)")

        if not dry_run:
            combined.to_csv(path, index=False)
        return added

    fn_added = _merge(new_funcs, func_cols, FN_MERGED, FN_DEDUP)
    fi_added = _merge(new_files, file_columns, FI_MERGED, FI_DEDUP)
    hu_added = _merge(new_hunks, hunk_cols, HU_MERGED, HU_DEDUP)
    return fn_added, fi_added, hu_added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--repo-cache', default=str(DATA / 'repo_cache'))
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    (DATA / 'logs').mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(DATA / 'logs' / 'gapfill_v4.log'),
        ]
    )

    pairs_df = load_pairs()
    repos = pairs_df['repo_url'].unique()
    logging.info(f"Gap-fill: {len(pairs_df)} FC hashes across {len(repos)} repos")
    logging.info(f"  FCs with VCC pairs:    {pairs_df['vcc_hashes'].apply(bool).sum()}")
    logging.info(f"  FCs without VCC pairs: {(~pairs_df['vcc_hashes'].apply(bool)).sum()}")

    # Explode vcc_hashes to match run_repo's expected input format
    # run_repo groups by fc_hash and collects vcc_hashes list per group
    def build_run_df(repo_rows):
        """Build the pairs DataFrame that run_repo expects."""
        rows = []
        for _, r in repo_rows.iterrows():
            vccs = r['vcc_hashes']
            if vccs:
                for v in vccs:
                    rows.append({'repo_url': r['repo_url'], 'fc_hash': r['fc_hash'], 'vcc_hash': v})
            else:
                # FC-only: use empty vcc_hash so _worker still processes the FC
                rows.append({'repo_url': r['repo_url'], 'fc_hash': r['fc_hash'], 'vcc_hash': None})
        df = pd.DataFrame(rows)
        return df

    os.makedirs(args.repo_cache, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GAPFILL_OUT.mkdir(parents=True, exist_ok=True)

    all_funcs, all_files, all_hunks = [], [], []
    total_repos = len(repos)

    for i, repo_url in enumerate(repos, 1):
        logging.info(f"[{i}/{total_repos}] {repo_url}")
        repo_rows = pairs_df[pairs_df['repo_url'] == repo_url]
        run_df = build_run_df(repo_rows)

        # For _worker: pass vcc_hashes as list per fc_hash
        # run_repo groups by fc_hash and builds tasks internally
        # But run_repo expects df with 'vcc_hash' column (one row per pair)
        # We need to adapt: pass the df without None vcc_hash rows to run_repo
        # but ensure FC-only commits are still processed via a direct _worker call

        fc_only = run_df[run_df['vcc_hash'].isna()]['fc_hash'].unique().tolist()
        has_vcc = run_df[run_df['vcc_hash'].notna()].copy()

        # Re-group VCC hashes per fc_hash for direct worker tasks
        from function_extraction_v4 import _worker, clone_or_get_repo
        import logging as _logging

        repo_path = clone_or_get_repo(repo_url, args.repo_cache)
        if not repo_path:
            logging.warning(f"  Could not clone {repo_url}, skipping")
            continue

        tasks = []

        # FC+VCC tasks
        if not has_vcc.empty:
            for fc_hash, grp in has_vcc.groupby('fc_hash'):
                vccs = grp['vcc_hash'].dropna().tolist()
                tasks.append({
                    'fc_hash': fc_hash,
                    'vcc_hashes': vccs,
                    'repo_path': repo_path,
                    'log_level': logging.INFO,
                })

        # FC-only tasks
        for fc_hash in fc_only:
            tasks.append({
                'fc_hash': fc_hash,
                'vcc_hashes': [],
                'repo_path': repo_path,
                'log_level': logging.INFO,
            })

        n_workers = min(args.workers, len(tasks))
        repo_funcs, repo_files, repo_hunks = [], [], []

        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(_worker, t): t['fc_hash'] for t in tasks}
            for future in as_completed(futures):
                fc_hash = futures[future]
                try:
                    res = future.result()
                    repo_funcs.extend(res['functions'])
                    repo_files.extend(res['files'])
                    repo_hunks.extend(res['hunks'])
                    s = res['stats']
                    logging.info(
                        f"  FC {fc_hash[:8]}: ok={s['fc_ok']} "
                        f"funcs={len(res['functions'])} "
                        f"vcc_total={s['vcc_total']} "
                        f"vcc_with_funcs={s['vcc_with_functions']}"
                    )
                except Exception as e:
                    logging.error(f"  FC {fc_hash[:8]} failed: {e}")

        all_funcs.extend(repo_funcs)
        all_files.extend(repo_files)
        all_hunks.extend(repo_hunks)
        logging.info(
            f"  Repo done: +{len(repo_funcs)} funcs, "
            f"+{len(repo_files)} files, +{len(repo_hunks)} hunks"
        )

    logging.info(f"\nTotal new records: {len(all_funcs)} funcs, "
                 f"{len(all_files)} files, {len(all_hunks)} hunks")

    logging.info("Deduplicating and appending to merged CSVs...")
    fn_added, fi_added, hu_added = deduplicate_and_append(
        all_funcs, all_files, all_hunks, args.dry_run
    )

    logging.info(f"\nGap-fill complete:")
    logging.info(f"  Functions added: {fn_added}")
    logging.info(f"  Files added:     {fi_added}")
    logging.info(f"  Hunks added:     {hu_added}")
    if args.dry_run:
        logging.info("  DRY RUN — no files written")


if __name__ == '__main__':
    main()
