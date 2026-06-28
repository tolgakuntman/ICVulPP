#!/usr/bin/env python3
"""
compute_sdlc_features_normal.py

Compute commit-level SDLC features for normal commits using raw GitHub data
in DATA_FINAL/sdlc/. Replicates the same logic used for VCC/FC commits in
metadata_fe.ipynb (pre-anchor window aggregation).

Outputs:
  DATA_FINAL/normals/all/commit_level_features_normal.csv
  DATA_FINAL/graph_data/final_commit_level_features_full.csv  (VCC/FC + normal merged)
"""

# Anchor CWD to project root so all 'DATA_FINAL/...' relative paths resolve consistently.
import os as _os
from pathlib import Path as _Path
_os.chdir(_Path(__file__).resolve().parents[1])

import pandas as pd
import numpy as np
import os

print("Loading data...", flush=True)

# ── Normal commits ─────────────────────────────────────────────────────────
normal = pd.read_csv(
    'DATA_FINAL/normals/all/commit_info_normal_all.csv',
    usecols=['hash', 'repo_url', 'author_date'],
    low_memory=False,
)
normal['author_date'] = pd.to_datetime(normal['author_date'], utc=True, errors='coerce')
normal['slug'] = normal['repo_url'].str.rstrip('/').str.split('github.com/').str[-1]
normal = normal.dropna(subset=['author_date', 'slug'])
print(f"  Normal commits: {len(normal):,}", flush=True)

# ── Raw SDLC data ──────────────────────────────────────────────────────────
print("Loading raw SDLC data...", flush=True)

issues_raw = pd.read_csv(
    'DATA_FINAL/sdlc/issues_export.csv',
    usecols=['repository_id', 'issue_id', 'created_at', 'closed_at'],
    low_memory=False,
)
issues_raw['created_at'] = pd.to_datetime(issues_raw['created_at'], utc=True, errors='coerce')
issues_raw['closed_at']  = pd.to_datetime(issues_raw['closed_at'],  utc=True, errors='coerce')
issues_raw = issues_raw.dropna(subset=['created_at'])
print(f"  Issues: {len(issues_raw):,}", flush=True)

prs_raw = pd.read_csv(
    'DATA_FINAL/sdlc/pr_export_v3.csv',
    usecols=['repository_id', 'pr_id', 'created_at', 'closed_at'],
    low_memory=False,
)
prs_raw['created_at'] = pd.to_datetime(prs_raw['created_at'], utc=True, errors='coerce')
prs_raw['closed_at']  = pd.to_datetime(prs_raw['closed_at'],  utc=True, errors='coerce')
prs_raw = prs_raw.dropna(subset=['created_at'])
print(f"  PRs: {len(prs_raw):,}", flush=True)

tags_raw = pd.read_csv(
    'DATA_FINAL/sdlc/release_tags_export.csv',
    usecols=['repository_id', 'tag_id', 'release_created_at'],
    low_memory=False,
)
tags_raw['release_created_at'] = pd.to_datetime(tags_raw['release_created_at'], utc=True, errors='coerce')
tags_raw = tags_raw.dropna(subset=['release_created_at'])
print(f"  Tags: {len(tags_raw):,}", flush=True)

# Index raw data by repo for fast lookup
issues_by_repo = {slug: grp for slug, grp in issues_raw.groupby('repository_id')}
prs_by_repo    = {slug: grp for slug, grp in prs_raw.groupby('repository_id')}
tags_by_repo   = {slug: grp for slug, grp in tags_raw.groupby('repository_id')}


# ── Feature computation ────────────────────────────────────────────────────
def compute_features_for_repo(commits_df, repo_slug):
    """
    For all commits in one repo, compute SDLC features using pre-anchor logic.
    commits_df has columns: hash, author_date (tz-aware datetime)
    """
    rows = []

    repo_issues = issues_by_repo.get(repo_slug)
    repo_prs    = prs_by_repo.get(repo_slug)
    repo_tags   = tags_by_repo.get(repo_slug)

    for _, commit in commits_df.iterrows():
        h      = commit['hash']
        anchor = commit['author_date']
        row    = {'hash': h}

        # ── Issue features ─────────────────────────────────────────────
        if repo_issues is not None:
            pre = repo_issues[repo_issues['created_at'] <= anchor].copy()
            if len(pre) > 0:
                pre['age_days'] = (anchor - pre['created_at']).dt.days
                pre['is_open']  = (
                    pre['closed_at'].isna() | (pre['closed_at'] > anchor)
                )
                row['issue_count']          = len(pre)
                row['issue_open_at_anchor'] = int(pre['is_open'].sum())
                row['issue_age_median']     = pre['age_days'].median()
            else:
                row['issue_count']          = 0
                row['issue_open_at_anchor'] = 0
                row['issue_age_median']     = np.nan
        else:
            row['issue_count']          = np.nan
            row['issue_open_at_anchor'] = np.nan
            row['issue_age_median']     = np.nan

        # ── PR features ────────────────────────────────────────────────
        if repo_prs is not None:
            pre = repo_prs[repo_prs['created_at'] <= anchor].copy()
            if len(pre) > 0:
                pre['age_days'] = (anchor - pre['created_at']).dt.days
                pre['is_open']  = (
                    pre['closed_at'].isna() | (pre['closed_at'] > anchor)
                )
                row['pr_count']          = len(pre)
                row['pr_open_at_anchor'] = int(pre['is_open'].sum())
                row['pr_age_median']     = pre['age_days'].median()
            else:
                row['pr_count']          = 0
                row['pr_open_at_anchor'] = 0
                row['pr_age_median']     = np.nan
        else:
            row['pr_count']          = np.nan
            row['pr_open_at_anchor'] = np.nan
            row['pr_age_median']     = np.nan

        # ── Tag features ───────────────────────────────────────────────
        if repo_tags is not None:
            pre = repo_tags[repo_tags['release_created_at'] <= anchor].copy()
            if len(pre) > 0:
                pre['age_days'] = (anchor - pre['release_created_at']).dt.days
                row['time_since_last_tag'] = pre['age_days'].min()
                row['tags_last_30d']  = int((pre['age_days'] <= 30).sum())
                row['tags_last_60d']  = int((pre['age_days'] <= 60).sum())
                row['tags_last_180d'] = int((pre['age_days'] <= 180).sum())
            else:
                row['time_since_last_tag'] = np.nan
                row['tags_last_30d']  = 0
                row['tags_last_60d']  = 0
                row['tags_last_180d'] = 0
        else:
            row['time_since_last_tag'] = np.nan
            row['tags_last_30d']  = np.nan
            row['tags_last_60d']  = np.nan
            row['tags_last_180d'] = np.nan

        rows.append(row)
    return rows


# ── Process all repos ──────────────────────────────────────────────────────
print(f"\nComputing SDLC features for {len(normal):,} commits across {normal['slug'].nunique()} repos...", flush=True)

all_rows = []
repos = sorted(normal['slug'].unique())
n_repos = len(repos)

for i, slug in enumerate(repos, 1):
    commits_df = normal[normal['slug'] == slug][['hash', 'author_date']]
    rows = compute_features_for_repo(commits_df, slug)
    all_rows.extend(rows)
    if i % 50 == 0 or i == n_repos:
        print(f"  {i}/{n_repos} repos done ({len(all_rows):,} commit rows)", flush=True)

features_df = pd.DataFrame(all_rows)
print(f"\nFeature rows: {len(features_df):,}", flush=True)

# Merge back with normal commit metadata
result = normal[['hash', 'repo_url', 'author_date']].merge(features_df, on='hash', how='left')
result['author_date'] = result['author_date'].astype(str)
result['commit_type'] = 'normal'
result['y_binary'] = 0

out_path = 'DATA_FINAL/normals/all/commit_level_features_normal.csv'
result.to_csv(out_path, index=False)
print(f"\n→ {out_path} ({len(result):,} rows)", flush=True)

# Coverage report
covered_i = result['issue_count'].notna().sum()
covered_p = result['pr_count'].notna().sum()
covered_t = result['time_since_last_tag'].notna().sum()
print(f"\nCoverage:")
print(f"  Issues : {covered_i:,}/{len(result):,} ({100*covered_i/len(result):.1f}%)")
print(f"  PRs    : {covered_p:,}/{len(result):,} ({100*covered_p/len(result):.1f}%)")
print(f"  Tags   : {covered_t:,}/{len(result):,} ({100*covered_t/len(result):.1f}%)")


# ── Merge with VCC/FC features → full table ────────────────────────────────
print("\nMerging with VCC/FC features...", flush=True)
vccfc = pd.read_csv('DATA_FINAL/graph_data/final_commit_level_features.csv', low_memory=False)
print(f"  VCC/FC features: {len(vccfc):,} rows")

# Align columns — keep only columns present in both
shared_cols = [c for c in vccfc.columns if c in result.columns]
missing_in_normal = [c for c in vccfc.columns if c not in result.columns]
if missing_in_normal:
    print(f"  Cols in VCC/FC but not normal (will be NaN): {missing_in_normal}")
    for c in missing_in_normal:
        result[c] = np.nan

full = pd.concat([vccfc, result[vccfc.columns]], ignore_index=True)
full_path = 'DATA_FINAL/graph_data/final_commit_level_features_full.csv'
full.to_csv(full_path, index=False)
print(f"→ {full_path} ({len(full):,} rows)")
print("\nDone.")
