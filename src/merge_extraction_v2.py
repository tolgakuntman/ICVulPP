#!/usr/bin/env python3
"""
Merge per-chunk outputs from function_extraction_v2.py into final CSVs.

Run after all SLURM array jobs complete:
    python src/merge_extraction_v2.py \
        --input-dir data_new/processed_v2 \
        --num-chunks 10 \
        --output-dir data_new/processed_v2

Outputs:
    file_info_v2.csv
    function_info_v2.csv
    hunk_info_v2.csv
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from typing import List

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data_structure import file_columns, function_columns

HUNK_COLUMNS = function_columns + ['node_type']

DEDUP_KEYS = {
    'file':     ['hash', 'filename', 'commit_label'],
    'function': ['hash', 'filename', 'name', 'before_change'],
    'hunk':     ['hash', 'filename', 'name', 'before_change'],
}


def merge_chunks(input_dir: str, num_chunks: int, prefix: str, columns: List[str],
                 dedup_keys: List[str]) -> pd.DataFrame:
    frames = []
    missing = []
    for i in range(num_chunks):
        path = os.path.join(input_dir, f'{prefix}_chunk{i}.csv')
        if os.path.exists(path):
            df = pd.read_csv(path, low_memory=False)
            frames.append(df)
            logging.info(f"  chunk {i:>2}: {len(df):>6} rows  ({path})")
        else:
            missing.append(i)
            logging.warning(f"  chunk {i:>2}: NOT FOUND  ({path})")

    if missing:
        logging.warning(f"Missing chunks: {missing}")

    if not frames:
        logging.error(f"No chunks found for {prefix}")
        return pd.DataFrame(columns=columns)

    merged = pd.concat(frames, ignore_index=True)
    before = len(merged)
    merged = merged.drop_duplicates(subset=dedup_keys)
    logging.info(f"  merged: {before} → {len(merged)} rows after dedup")
    return merged


def check_chunk_status(input_dir: str, num_chunks: int):
    """Print a summary table of checkpoint files."""
    logging.info("\nChunk status (from checkpoint files):")
    logging.info(f"  {'Chunk':>5}  {'Done':>6}  {'Total':>6}  {'%':>5}  "
                 f"{'Files':>6}  {'Funcs':>6}  {'Hunks':>5}  "
                 f"{'VCC fn%':>7}  {'VCC ok%':>7}")
    for i in range(num_chunks):
        cp_path = os.path.join(input_dir, f'checkpoint_chunk{i}.json')
        if not os.path.exists(cp_path):
            logging.info(f"  {i:>5}  {'NOT FOUND':>6}")
            continue
        with open(cp_path) as f:
            cp = json.load(f)
        cov = cp.get('coverage', {})
        rec = cp.get('records', {})
        vt = cov.get('vcc_total', 0)
        fn_pct = cov.get('vcc_with_functions', 0) / vt * 100 if vt else 0
        ok_pct = (vt - cov.get('vcc_nothing', 0)) / vt * 100 if vt else 0
        logging.info(
            f"  {i:>5}  {cp.get('fc_groups_done',0):>6}  {cp.get('fc_groups_total',0):>6}  "
            f"{cp.get('pct_complete',0):>5.1f}  "
            f"{rec.get('files',0):>6}  {rec.get('functions',0):>6}  {rec.get('hunks',0):>5}  "
            f"{fn_pct:>7.1f}  {ok_pct:>7.1f}"
        )


def parse_args():
    p = argparse.ArgumentParser(description="Merge per-chunk extraction outputs")
    _DATA = Path(__file__).resolve().parents[1] / 'DATA_FINAL' / 'normals' / 'processed_v2'
    p.add_argument('--input-dir',  default=str(_DATA))
    p.add_argument('--output-dir', default=str(_DATA))
    p.add_argument('--num-chunks', type=int, default=20)
    p.add_argument('--log-level',  default='INFO',
                   choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s %(levelname)s %(message)s',
    )

    logging.info(f"Merging {args.num_chunks} chunks from {args.input_dir}")
    check_chunk_status(args.input_dir, args.num_chunks)

    os.makedirs(args.output_dir, exist_ok=True)

    for name, prefix, columns, dedup in [
        ('file',     'file_info_v2',     file_columns,    DEDUP_KEYS['file']),
        ('function', 'function_info_v2', function_columns, DEDUP_KEYS['function']),
        ('hunk',     'hunk_info_v2',     HUNK_COLUMNS,    DEDUP_KEYS['hunk']),
    ]:
        logging.info(f"\nMerging {name} records:")
        df = merge_chunks(args.input_dir, args.num_chunks, prefix, columns, dedup)

        # Ensure all schema columns are present
        for col in columns:
            if col not in df.columns:
                df[col] = ''
        df = df[columns]

        out = os.path.join(args.output_dir, f'{prefix}.csv')
        df.to_csv(out, index=False)
        logging.info(f"  → {out}  ({len(df)} records, {df['hash'].nunique()} unique hashes)")

    logging.info("\nMerge complete.")


if __name__ == '__main__':
    main()
