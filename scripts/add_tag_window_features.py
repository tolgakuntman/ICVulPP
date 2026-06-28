#!/usr/bin/env python3
"""
add_tag_window_features.py

Add before/after release tag features to final_commit_level_features_full.csv:
  prev_tag_dt           — datetime of most recent tag before anchor
  next_tag_dt           — datetime of first tag after anchor
  days_to_next_tag      — (next_tag_dt − anchor).days  (NaN if no next tag)
  release_cycle_position — days_since_prev / (days_since_prev + days_to_next)  (NaN if either missing)
  has_prev_tag          — 1 if prev tag found
  has_next_tag          — 1 if next tag found

VCC/FC: merged from DATA_FINAL/sdlc_features/final_commit_level_features.csv (already computed)
Normal: computed from DATA_FINAL/sdlc/release_tags_export.csv

Output: DATA_FINAL/graph_data/final_commit_level_features_full.csv (in-place update)
"""

# Anchor CWD to project root so all 'DATA_FINAL/...' relative paths resolve consistently.
import os as _os
from pathlib import Path as _Path
_os.chdir(_Path(__file__).resolve().parents[1])

import pandas as pd
import numpy as np

TD = lambda d: pd.Timedelta(days=d)

print("Loading full features table...", flush=True)
full = pd.read_csv('DATA_FINAL/graph_data/final_commit_level_features_full.csv', low_memory=False)
print(f"  {len(full):,} rows", flush=True)

# ── VCC/FC: pull tag window cols from sdlc_features ──────────────────────────
print("Loading VCC/FC extended tag features...", flush=True)
sdlc = pd.read_csv(
    'DATA_FINAL/sdlc_features/final_commit_level_features.csv',
    usecols=['hash', 'prev_tag_dt', 'next_tag_dt',
             'days_to_next_tag', 'release_cycle_position',
             'has_prev_tag', 'has_next_tag'],
    low_memory=False,
)
print(f"  {len(sdlc):,} VCC/FC rows with tag features", flush=True)

TAG_COLS = ['prev_tag_dt', 'next_tag_dt', 'days_to_next_tag',
            'release_cycle_position', 'has_prev_tag', 'has_next_tag']

# ── Normal: compute from sdlc_raw ────────────────────────────────────────────
print("Loading raw tags for normal commits...", flush=True)
tags_raw = pd.read_csv(
    'DATA_FINAL/sdlc/release_tags_export.csv',
    usecols=['repository_id', 'tag_id', 'release_created_at'],
    low_memory=False,
)
tags_raw['release_created_at'] = pd.to_datetime(
    tags_raw['release_created_at'], utc=True, errors='coerce')
tags_raw = tags_raw.dropna(subset=['release_created_at'])
tags_by_repo = {s: g for s, g in tags_raw.groupby('repository_id')}
print(f"  Tags loaded for {len(tags_by_repo)} repos", flush=True)

# Load normal commit info (hash, slug, anchor_dt)
normal_ci = pd.read_csv(
    'DATA_FINAL/normals/all/commit_info_normal_all.csv',
    usecols=['hash', 'repo_url', 'author_date'],
    low_memory=False,
)
normal_ci['anchor_dt'] = pd.to_datetime(normal_ci['author_date'], utc=True, errors='coerce')
normal_ci['slug'] = normal_ci['repo_url'].str.rstrip('/').str.split('github.com/').str[-1]
normal_ci = normal_ci.dropna(subset=['anchor_dt', 'slug'])

print(f"Computing tag window features for {len(normal_ci):,} normal commits...", flush=True)
rows = []
repos = sorted(normal_ci['slug'].unique())
n_repos = len(repos)

for i, slug in enumerate(repos, 1):
    repo_tags = tags_by_repo.get(slug)
    cdf = normal_ci[normal_ci['slug'] == slug]

    for _, c in cdf.iterrows():
        h   = c['hash']
        anc = c['anchor_dt']
        row = {'hash': h}

        if repo_tags is not None:
            before = repo_tags[repo_tags['release_created_at'] <= anc]
            after  = repo_tags[repo_tags['release_created_at'] >  anc]

            if len(before) > 0:
                prev_dt = before.loc[before['release_created_at'].idxmax(), 'release_created_at']
                row['prev_tag_dt']  = str(prev_dt)
                row['has_prev_tag'] = 1
                row['days_since_prev'] = (anc - prev_dt).total_seconds() / 86400
            else:
                row['prev_tag_dt']     = None
                row['has_prev_tag']    = 0
                row['days_since_prev'] = np.nan

            if len(after) > 0:
                next_dt = after.loc[after['release_created_at'].idxmin(), 'release_created_at']
                row['next_tag_dt']    = str(next_dt)
                row['has_next_tag']   = 1
                row['days_to_next_tag'] = (next_dt - anc).total_seconds() / 86400
            else:
                row['next_tag_dt']      = None
                row['has_next_tag']     = 0
                row['days_to_next_tag'] = np.nan
        else:
            row.update({'prev_tag_dt': None, 'next_tag_dt': None,
                        'has_prev_tag': 0, 'has_next_tag': 0,
                        'days_since_prev': np.nan, 'days_to_next_tag': np.nan})

        # release_cycle_position
        dsp = row['days_since_prev']
        dtn = row['days_to_next_tag']
        if pd.notna(dsp) and pd.notna(dtn):
            total = dsp + dtn
            row['release_cycle_position'] = dsp / max(total, 1e-9)
        else:
            row['release_cycle_position'] = np.nan

        rows.append(row)

    if i % 100 == 0 or i == n_repos:
        print(f"  {i}/{n_repos} repos done", flush=True)

normal_tags = pd.DataFrame(rows).drop(columns=['days_since_prev'], errors='ignore')

# ── Merge everything into full table ─────────────────────────────────────────
print("\nMerging tag features into full table...", flush=True)

# Drop any existing tag cols to avoid duplication
full = full.drop(columns=[c for c in TAG_COLS if c in full.columns], errors='ignore')

# Combine VCC/FC and normal tag features
all_tags = pd.concat([
    sdlc[['hash'] + TAG_COLS],
    normal_tags[['hash'] + TAG_COLS],
], ignore_index=True).drop_duplicates(subset=['hash'])

full = full.merge(all_tags, on='hash', how='left')

# Fill has_prev/has_next with 0 where missing (no tag data for that repo)
full['has_prev_tag'] = full['has_prev_tag'].fillna(0).astype(int)
full['has_next_tag'] = full['has_next_tag'].fillna(0).astype(int)

# ── Save ─────────────────────────────────────────────────────────────────────
out_path = 'DATA_FINAL/graph_data/final_commit_level_features_full.csv'
full.to_csv(out_path, index=False)
print(f"\n→ {out_path} ({len(full):,} rows, {len(full.columns)} cols)", flush=True)

# Coverage report
print("\nTag feature coverage:")
for col in TAG_COLS:
    if col in full.columns:
        vcc_pct = full[full['y_binary'] == 1][col].notna().mean() * 100
        nor_pct = full[full['y_binary'] == 0][col].notna().mean() * 100
        print(f"  {col:30s}  VCC={vcc_pct:.0f}%  Normal={nor_pct:.0f}%")

print("\nDone.")
