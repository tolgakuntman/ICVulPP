#!/usr/bin/env python3
"""
create_full_tables.py — Clean normal commit data, merge with FFmpeg batch,
and produce full production-ready tables.

Steps:
  1. Remove 5 leaked VCC/FC hashes from normal (main batch)
  2. Remove 6 cross-batch duplicates from FFmpeg batch (keep main version)
  3. Concat main + FFmpeg into combined normal CSVs (data/normal_commits_all/)
  4. Append combined normals to production tables → new *_full.csv files

Output files:
  data/normal_commits_all/commit_info_normal_all.csv
  data/normal_commits_all/file_info_normal_all.csv
  data/normal_commits_all/function_info_normal_all.csv
  data/normal_commits_all/ownership_normal_all.csv

  data/graph_data/commit_info_full.csv
  data_new/processed_v4_fixed/file_info_full.csv
  data_new/processed_v4_fixed/function_info_full.csv
  data/graph_data/ownership_window_full.csv
"""

import os
from pathlib import Path
import pandas as pd

# Paths — script-location relative, OS-independent.
_D = Path(__file__).resolve().parents[1] / "DATA_FINAL"

LEAKED_HASHES = {
    '65000a7fd9eea62359e6d6714f17b94a99a82edd',
    'df167c7db545953bb7f71c72e98e7a3ca0c793bf',
    '72794dc3523bbd5bb370de3c5857cb736c387e18',
    'f17bfd9f1da05f30f23a4dd05e9d2363e1406948',
    'ca432e3f0443fd6b35db62b7587f3203062b35bf',
}

MAIN_DIR    = str(_D / 'normals' / 'main')
FFMPEG_DIR  = str(_D / 'normals' / 'ffmpeg')
ALL_DIR     = str(_D / 'normals' / 'all')
os.makedirs(ALL_DIR, exist_ok=True)
(_D / 'graph_data').mkdir(parents=True, exist_ok=True)
(_D / 'v4').mkdir(parents=True, exist_ok=True)

PROD = {
    'commits':   str(_D / 'graph_data' / 'commit_info.csv'),
    'files':     str(_D / 'v4' / 'file_info_v4_merged.csv'),
    'functions': str(_D / 'v4' / 'function_info_v4_merged.csv'),
    'ownership': str(_D / 'graph_data' / 'ownership_window.csv'),
}
FULL = {
    'commits':   str(_D / 'graph_data' / 'commit_info_full.csv'),
    'files':     str(_D / 'v4' / 'file_info_full.csv'),
    'functions': str(_D / 'v4' / 'function_info_full.csv'),
    'ownership': str(_D / 'graph_data' / 'ownership_window_full.csv'),
}

def log(msg):
    print(msg, flush=True)


# ── Step 1 & 2: clean + merge normal commit_info ─────────────────────────────
log('\n=== STEP 1–2: Clean & merge commit_info ===')
ci_main   = pd.read_csv(f'{MAIN_DIR}/commit_info_normal.csv', low_memory=False)
ci_ffmpeg = pd.read_csv(f'{FFMPEG_DIR}/commit_info_normal_job_0.csv', low_memory=False)

log(f'  Main:   {len(ci_main):,} rows')
log(f'  FFmpeg: {len(ci_ffmpeg):,} rows')

# Remove leaked hashes from main batch
ci_main = ci_main[~ci_main['hash'].isin(LEAKED_HASHES)]
log(f'  Main after removing 5 leaked hashes: {len(ci_main):,} rows')

# Remove cross-batch duplicates from FFmpeg (keep main version)
ffmpeg_dupes = ci_ffmpeg['hash'].isin(set(ci_main['hash']))
log(f'  FFmpeg duplicates with main: {ffmpeg_dupes.sum()}')
ci_ffmpeg = ci_ffmpeg[~ffmpeg_dupes]

ci_all = pd.concat([ci_main, ci_ffmpeg], ignore_index=True)
log(f'  Combined: {len(ci_all):,} rows')
ci_all.to_csv(f'{ALL_DIR}/commit_info_normal_all.csv', index=False)
log(f'  → {ALL_DIR}/commit_info_normal_all.csv')

# Determine the clean set of normal hashes for filtering other tables
clean_normal_hashes = set(ci_all['hash'])


# ── Step 3a: merge function_info ─────────────────────────────────────────────
log('\n=== STEP 3a: Clean & merge function_info ===')
fu_main   = pd.read_csv(f'{MAIN_DIR}/function_info_normal.csv', low_memory=False)
fu_ffmpeg = pd.read_csv(f'{FFMPEG_DIR}/function_info_normal_job_0.csv', low_memory=False)

log(f'  Main:   {len(fu_main):,} rows')
log(f'  FFmpeg: {len(fu_ffmpeg):,} rows')

fu_main   = fu_main[fu_main['hash'].isin(clean_normal_hashes)]
fu_ffmpeg = fu_ffmpeg[fu_ffmpeg['hash'].isin(clean_normal_hashes)]
fu_all    = pd.concat([fu_main, fu_ffmpeg], ignore_index=True)

log(f'  Combined (cleaned): {len(fu_all):,} rows')
fu_all.to_csv(f'{ALL_DIR}/function_info_normal_all.csv', index=False)
log(f'  → {ALL_DIR}/function_info_normal_all.csv')


# ── Step 3b: merge file_info ─────────────────────────────────────────────────
log('\n=== STEP 3b: Clean & merge file_info ===')
fi_main   = pd.read_csv(f'{MAIN_DIR}/file_info_normal.csv', low_memory=False)
fi_ffmpeg = pd.read_csv(f'{FFMPEG_DIR}/file_info_normal_job_0.csv', low_memory=False)

log(f'  Main:   {len(fi_main):,} rows')
log(f'  FFmpeg: {len(fi_ffmpeg):,} rows')

fi_main   = fi_main[fi_main['hash'].isin(clean_normal_hashes)]
fi_ffmpeg = fi_ffmpeg[fi_ffmpeg['hash'].isin(clean_normal_hashes)]
fi_all    = pd.concat([fi_main, fi_ffmpeg], ignore_index=True)

log(f'  Combined (cleaned): {len(fi_all):,} rows')
fi_all.to_csv(f'{ALL_DIR}/file_info_normal_all.csv', index=False)
log(f'  → {ALL_DIR}/file_info_normal_all.csv')


# ── Step 3c: merge ownership ─────────────────────────────────────────────────
log('\n=== STEP 3c: Clean & merge ownership ===')
ow_main   = pd.read_csv(f'{MAIN_DIR}/ownership_normal.csv', low_memory=False)
ow_ffmpeg = pd.read_csv(f'{FFMPEG_DIR}/ownership_normal_job_0.csv', low_memory=False)

log(f'  Main:   {len(ow_main):,} rows')
log(f'  FFmpeg: {len(ow_ffmpeg):,} rows')

ow_main   = ow_main[ow_main['commit_hash'].isin(clean_normal_hashes)]
ow_ffmpeg = ow_ffmpeg[ow_ffmpeg['commit_hash'].isin(clean_normal_hashes)]
ow_all    = pd.concat([ow_main, ow_ffmpeg], ignore_index=True)

log(f'  Combined (cleaned): {len(ow_all):,} rows')
ow_all.to_csv(f'{ALL_DIR}/ownership_normal_all.csv', index=False)
log(f'  → {ALL_DIR}/ownership_normal_all.csv')


# ── Step 4: create full production tables ────────────────────────────────────
log('\n=== STEP 4: Create full production tables ===')

# commit_info_full
log('\n  commit_info_full...')
prod_ci = pd.read_csv(PROD['commits'], low_memory=False)
log(f'    Production: {len(prod_ci):,} rows')
full_ci = pd.concat([prod_ci, ci_all], ignore_index=True)
log(f'    Full:       {len(full_ci):,} rows (VCC/FC + normal)')
full_ci.to_csv(FULL['commits'], index=False)
log(f'    → {FULL["commits"]}')

# function_info_full
log('\n  function_info_full...')
prod_fu = pd.read_csv(PROD['functions'], low_memory=False)
log(f'    Production: {len(prod_fu):,} rows')
full_fu = pd.concat([prod_fu, fu_all], ignore_index=True)
log(f'    Full:       {len(full_fu):,} rows')
full_fu.to_csv(FULL['functions'], index=False)
log(f'    → {FULL["functions"]}')

# file_info_full (large — stream production file in chunks)
log('\n  file_info_full (large file — writing in chunks)...')
# Write normal file_info first, then append production in chunks
fi_all.to_csv(FULL['files'], index=False)
chunk_size = 50_000
prod_fi_iter = pd.read_csv(PROD['files'], chunksize=chunk_size, low_memory=False)
prod_rows = 0
for chunk in prod_fi_iter:
    chunk.to_csv(FULL['files'], mode='a', header=False, index=False)
    prod_rows += len(chunk)
log(f'    Production rows appended: {prod_rows:,}')
log(f'    Normal rows: {len(fi_all):,}')
log(f'    → {FULL["files"]}')

# ownership_full
log('\n  ownership_window_full...')
prod_ow = pd.read_csv(PROD['ownership'], low_memory=False)
log(f'    Production: {len(prod_ow):,} rows')
full_ow = pd.concat([prod_ow, ow_all], ignore_index=True)
log(f'    Full:       {len(full_ow):,} rows')
full_ow.to_csv(FULL['ownership'], index=False)
log(f'    → {FULL["ownership"]}')


# ── Summary ──────────────────────────────────────────────────────────────────
log('\n=== SUMMARY ===')
log(f'  commit_info_full   : {len(full_ci):,} rows  ({len(prod_ci):,} VCC/FC + {len(ci_all):,} normal)')
log(f'  function_info_full : {len(full_fu):,} rows  ({len(prod_fu):,} VCC/FC + {len(fu_all):,} normal)')
log(f'  file_info_full     : {prod_rows + len(fi_all):,} rows  ({prod_rows:,} VCC/FC + {len(fi_all):,} normal)')
log(f'  ownership_full     : {len(full_ow):,} rows  ({len(prod_ow):,} VCC/FC + {len(ow_all):,} normal)')
log('\nDone.')
