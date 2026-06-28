#!/usr/bin/env python3
"""
compute_commit_author_normal.py

Build commit_author_clean equivalent for normal commits.
Extracts author/committer emails from commit_info and maps to dev_ids
from developer_info_clean.csv.

Outputs:
  DATA_FINAL/normals/all/commit_author_normal.csv
  DATA_FINAL/graph_data/commit_author_full.csv  (existing + normal merged)
"""

# Anchor CWD to project root so all 'DATA_FINAL/...' relative paths resolve consistently.
import os as _os
from pathlib import Path as _Path
_os.chdir(_Path(__file__).resolve().parents[1])

import re
import pandas as pd

EMAIL_RE = re.compile(r'<([^>]+)>')

def extract_email(s):
    if pd.isna(s):
        return None
    m = EMAIL_RE.search(str(s))
    if m:
        return m.group(1).strip().lower()
    s = str(s).strip()
    if '@' in s:
        return s.lower()
    return None


print("Loading commit_info_normal_all...", flush=True)
normal = pd.read_csv(
    'DATA_FINAL/normals/all/commit_info_normal_all.csv',
    usecols=['hash', 'author', 'committer'],
    low_memory=False,
)
print(f"  {len(normal):,} commits", flush=True)

normal['author_email']    = normal['author'].apply(extract_email)
normal['committer_email'] = normal['committer'].apply(extract_email)

# Build long-format author table (author + committer rows)
author_rows = normal[['hash', 'author_email']].rename(columns={'author_email': 'dev_id'})
author_rows['role'] = 'author'

committer_rows = normal[['hash', 'committer_email']].rename(columns={'committer_email': 'dev_id'})
committer_rows['role'] = 'committer'

# Drop same author==committer rows (keep only author in that case)
merged = pd.concat([author_rows, committer_rows], ignore_index=True)
merged = merged.dropna(subset=['dev_id'])

# Remove exact duplicates (same hash+dev_id+role)
merged = merged.drop_duplicates()

# Remove committer rows where committer == author for same commit
both = merged.pivot_table(index='hash', columns='role', values='dev_id', aggfunc='first').reset_index()
if 'author' in both.columns and 'committer' in both.columns:
    same = both[both['author'] == both['committer']]['hash']
    merged = merged[~((merged['hash'].isin(same)) & (merged['role'] == 'committer'))]

merged = merged[['hash', 'role', 'dev_id']].rename(columns={'hash': 'commit_hash'})
print(f"  Author rows: {len(merged):,}", flush=True)

# Check overlap with existing developer_info_clean
devs = pd.read_csv('DATA_FINAL/graph_data/developer_info_clean.csv', usecols=['dev_id'], low_memory=False)
known_devs = set(devs['dev_id'].dropna().str.lower())
new_devs = set(merged['dev_id'].dropna().str.lower()) - known_devs
print(f"  Known devs matched: {len(set(merged['dev_id'].str.lower()) & known_devs):,}", flush=True)
print(f"  New devs (not in developer_info_clean): {len(new_devs):,}", flush=True)

out_path = 'DATA_FINAL/normals/all/commit_author_normal.csv'
merged.to_csv(out_path, index=False)
print(f"→ {out_path} ({len(merged):,} rows)", flush=True)

# Merge with existing commit_author_clean
existing = pd.read_csv('DATA_FINAL/graph_data/commit_author_clean.csv', low_memory=False)
print(f"\nExisting commit_author_clean: {len(existing):,} rows", flush=True)
full = pd.concat([existing, merged], ignore_index=True).drop_duplicates()
full_path = 'DATA_FINAL/graph_data/commit_author_full.csv'
full.to_csv(full_path, index=False)
print(f"→ {full_path} ({len(full):,} rows)", flush=True)
print("Done.")
