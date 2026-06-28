#!/usr/bin/env python3
"""
compute_sdlc_full_normal.py

Compute the FULL set of SDLC features for normal commits, matching the
column schema of DATA_FINAL/graph_data/final_commit_level_features.csv.

Uses DATA_FINAL/sdlc/ (issues, PRs, tags indexed by owner/repo slug).

Derived features computed (same formulas as src/compute_sdlc_features.py):
  issue_age_median        — median age of pre-anchor open issues
  issue_open_at_anchor    — issues open at anchor created in [anchor−180d, anchor]
  issue_close_rate_180d   — closed_[anc−180,anc] / max(created_[anc−180,anc+180], 1)
  pr_age_median           — median age of pre-anchor open PRs
  pr_count                — PRs open at anchor created in [anchor−180d, anchor]
  pr_merge_or_close_rate_180d — closed_[anc−180,anc] / max(created_[anc−180,anc+180], 1)
  pr_to_issue_open_ratio_90d  — pr_90d / max(iss_90d, 1)
  time_since_last_tag     — days since most recent pre-anchor tag
  tags_last_180d          — tags in [anchor−180d, anchor]
  activity_since_last_tag — (PR+issue creations in [prev_tag, anchor]) / days × 30
  has_release_pressure_180d — 1 if tags_last_180d > 0
  has_issue_pr_gap        — 1 if issue_open_at_anchor > 0 AND pr_count == 0
  commit_datetime         — author_date

Outputs:
  DATA_FINAL/normals/all/commit_level_features_normal_v2.csv
  DATA_FINAL/graph_data/final_commit_level_features_full.csv   (rebuilt)
"""

# Anchor CWD to project root so all 'DATA_FINAL/...' relative paths resolve consistently.
import os as _os
from pathlib import Path as _Path
_os.chdir(_Path(__file__).resolve().parents[1])

import pandas as pd
import numpy as np

TD = lambda d: pd.Timedelta(days=d)

print("Loading data...", flush=True)
normal = pd.read_csv(
    'DATA_FINAL/normals/all/commit_info_normal_all.csv',
    usecols=['hash', 'repo_url', 'author_date'],
    low_memory=False,
)
normal['anchor_dt'] = pd.to_datetime(normal['author_date'], utc=True, errors='coerce')
normal['slug'] = normal['repo_url'].str.rstrip('/').str.split('github.com/').str[-1]
normal = normal.dropna(subset=['anchor_dt', 'slug'])
print(f"  Normal commits: {len(normal):,} across {normal['slug'].nunique()} repos", flush=True)

# ── Raw SDLC ─────────────────────────────────────────────────────────────────
print("Loading raw SDLC...", flush=True)
issues_raw = pd.read_csv(
    'DATA_FINAL/sdlc/issues_export.csv',
    usecols=['repository_id', 'issue_id', 'created_at', 'closed_at'],
    low_memory=False,
)
issues_raw['created_at'] = pd.to_datetime(issues_raw['created_at'], utc=True, errors='coerce')
issues_raw['closed_at']  = pd.to_datetime(issues_raw['closed_at'],  utc=True, errors='coerce')
issues_raw = issues_raw.dropna(subset=['created_at'])

prs_raw = pd.read_csv(
    'DATA_FINAL/sdlc/pr_export_v3.csv',
    usecols=['repository_id', 'pr_id', 'created_at', 'closed_at'],
    low_memory=False,
)
prs_raw['created_at'] = pd.to_datetime(prs_raw['created_at'], utc=True, errors='coerce')
prs_raw['closed_at']  = pd.to_datetime(prs_raw['closed_at'],  utc=True, errors='coerce')
prs_raw = prs_raw.dropna(subset=['created_at'])

tags_raw = pd.read_csv(
    'DATA_FINAL/sdlc/release_tags_export.csv',
    usecols=['repository_id', 'tag_id', 'release_created_at'],
    low_memory=False,
)
tags_raw['release_created_at'] = pd.to_datetime(
    tags_raw['release_created_at'], utc=True, errors='coerce')
tags_raw = tags_raw.dropna(subset=['release_created_at'])

print(f"  Issues: {len(issues_raw):,}  PRs: {len(prs_raw):,}  Tags: {len(tags_raw):,}", flush=True)

issues_by_repo = {s: g for s, g in issues_raw.groupby('repository_id')}
prs_by_repo    = {s: g for s, g in prs_raw.groupby('repository_id')}
tags_by_repo   = {s: g for s, g in tags_raw.groupby('repository_id')}


# ── Per-commit feature computation ─────────────────────────────────────────
def compute_features(commits_df, slug):
    repo_iss  = issues_by_repo.get(slug)
    repo_prs  = prs_by_repo.get(slug)
    repo_tags = tags_by_repo.get(slug)
    rows = []

    for _, c in commits_df.iterrows():
        h   = c['hash']
        anc = c['anchor_dt']
        row = {'hash': h, 'commit_datetime': str(anc)}

        # ── Issues ──────────────────────────────────────────────────────
        if repo_iss is not None:
            pre = repo_iss[repo_iss['created_at'] <= anc]
            if len(pre) > 0:
                is_open_mask = pre['closed_at'].isna() | (pre['closed_at'] > anc)
                open_pre = pre[is_open_mask]
                age = (anc - open_pre['created_at']).dt.days
                row['issue_age_median'] = age.median() if len(age) > 0 else np.nan

                # issue_open_at_anchor = open issues created in [anc-180d, anc]
                w180 = pre[pre['created_at'] >= anc - TD(180)]
                w180_open = w180[w180['closed_at'].isna() | (w180['closed_at'] > anc)]
                row['issue_open_at_anchor'] = len(w180_open)

                # issue_close_rate_180d
                closed_180 = repo_iss[
                    (repo_iss['closed_at'] >= anc - TD(180)) &
                    (repo_iss['closed_at'] <= anc)
                ]
                total_180 = repo_iss[
                    (repo_iss['created_at'] >= anc - TD(180)) &
                    (repo_iss['created_at'] <= anc + TD(180))
                ]
                row['issue_close_rate_180d'] = (
                    len(closed_180) / max(len(total_180), 1)
                )

                # iss_90d_count (for ratio)
                iss_90 = repo_iss[
                    ((repo_iss['created_at'] >= anc - TD(90)) & (repo_iss['created_at'] <= anc)) |
                    ((repo_iss['closed_at'] >= anc - TD(90)) & (repo_iss['closed_at'] <= anc))
                ]
                row['_iss_90d'] = len(iss_90)
            else:
                row['issue_age_median']      = np.nan
                row['issue_open_at_anchor']  = 0
                row['issue_close_rate_180d'] = 0.0
                row['_iss_90d']              = 0
        else:
            row['issue_age_median']      = np.nan
            row['issue_open_at_anchor']  = np.nan
            row['issue_close_rate_180d'] = np.nan
            row['_iss_90d']              = np.nan

        # ── PRs ─────────────────────────────────────────────────────────
        if repo_prs is not None:
            pre = repo_prs[repo_prs['created_at'] <= anc]
            if len(pre) > 0:
                is_open_mask = pre['closed_at'].isna() | (pre['closed_at'] > anc)
                open_pre = pre[is_open_mask]
                age = (anc - open_pre['created_at']).dt.days
                row['pr_age_median'] = age.median() if len(age) > 0 else np.nan

                # pr_count = open PRs created in [anc-180d, anc]
                w180 = pre[pre['created_at'] >= anc - TD(180)]
                w180_open = w180[w180['closed_at'].isna() | (w180['closed_at'] > anc)]
                row['pr_count'] = len(w180_open)

                # pr_merge_or_close_rate_180d
                closed_180 = repo_prs[
                    (repo_prs['closed_at'] >= anc - TD(180)) &
                    (repo_prs['closed_at'] <= anc)
                ]
                total_180 = repo_prs[
                    (repo_prs['created_at'] >= anc - TD(180)) &
                    (repo_prs['created_at'] <= anc + TD(180))
                ]
                row['pr_merge_or_close_rate_180d'] = (
                    len(closed_180) / max(len(total_180), 1)
                )

                # pr_90d_count (for ratio)
                pr_90 = repo_prs[
                    ((repo_prs['created_at'] >= anc - TD(90)) & (repo_prs['created_at'] <= anc)) |
                    ((repo_prs['closed_at'] >= anc - TD(90)) & (repo_prs['closed_at'] <= anc))
                ]
                row['_pr_90d'] = len(pr_90)
            else:
                row['pr_age_median']               = np.nan
                row['pr_count']                    = 0
                row['pr_merge_or_close_rate_180d'] = 0.0
                row['_pr_90d']                     = 0
        else:
            row['pr_age_median']               = np.nan
            row['pr_count']                    = np.nan
            row['pr_merge_or_close_rate_180d'] = np.nan
            row['_pr_90d']                     = np.nan

        # ── Tags ────────────────────────────────────────────────────────
        if repo_tags is not None:
            pre = repo_tags[repo_tags['release_created_at'] <= anc]
            if len(pre) > 0:
                age = (anc - pre['release_created_at']).dt.days
                row['time_since_last_tag'] = age.min()
                row['tags_last_180d']      = int((age <= 180).sum())
                # prev_tag_dt for activity window
                prev_tag_dt = pre.loc[pre['release_created_at'].idxmax(), 'release_created_at']
                row['_prev_tag_dt'] = prev_tag_dt
            else:
                row['time_since_last_tag'] = np.nan
                row['tags_last_180d']      = 0
                row['_prev_tag_dt']        = None
        else:
            row['time_since_last_tag'] = np.nan
            row['tags_last_180d']      = np.nan
            row['_prev_tag_dt']        = None

        # ── Activity since last tag ─────────────────────────────────────
        prev_tag = row.get('_prev_tag_dt')
        window_start = prev_tag if prev_tag is not None else (anc - TD(180))
        days = max((anc - window_start).total_seconds() / 86400, 1)

        activity_pr  = 0
        activity_iss = 0
        if repo_prs is not None:
            activity_pr = len(repo_prs[
                (repo_prs['created_at'] >= window_start) &
                (repo_prs['created_at'] <= anc)
            ])
        if repo_iss is not None:
            activity_iss = len(repo_iss[
                (repo_iss['created_at'] >= window_start) &
                (repo_iss['created_at'] <= anc)
            ])
        row['activity_since_last_tag'] = (activity_pr + activity_iss) / days * 30

        rows.append(row)
    return rows


# ── Process all repos ────────────────────────────────────────────────────────
print(f"\nComputing features for {len(normal):,} commits...", flush=True)
all_rows = []
repos = sorted(normal['slug'].unique())
n_repos = len(repos)

for i, slug in enumerate(repos, 1):
    cdf = normal[normal['slug'] == slug][['hash', 'anchor_dt']]
    all_rows.extend(compute_features(cdf, slug))
    if i % 50 == 0 or i == n_repos:
        print(f"  {i}/{n_repos} repos, {len(all_rows):,} commits done", flush=True)

feat = pd.DataFrame(all_rows)

# ── Derived composite features ───────────────────────────────────────────────
feat['pr_to_issue_open_ratio_90d'] = (
    feat['_pr_90d'] / feat['_iss_90d'].clip(lower=1)
).where(feat['_pr_90d'].notna() & feat['_iss_90d'].notna())

feat['has_release_pressure_180d'] = (
    (feat['tags_last_180d'].fillna(0) > 0).astype(int)
)

feat['has_issue_pr_gap'] = (
    ((feat['issue_open_at_anchor'].fillna(0) > 0) &
     (feat['pr_count'].fillna(0) == 0)).astype(int)
)

# Drop temp columns
feat = feat.drop(columns=['_iss_90d', '_pr_90d', '_prev_tag_dt'], errors='ignore')

# Merge back repo_url and y_binary
feat = normal[['hash', 'repo_url', 'author_date']].merge(feat, on='hash', how='left')
feat['commit_datetime'] = feat['commit_datetime'].fillna(feat['author_date'])
feat['y_binary'] = 0

# ── Coverage report ──────────────────────────────────────────────────────────
print(f"\nFeature rows: {len(feat):,}")
for col in ['issue_close_rate_180d', 'pr_merge_or_close_rate_180d',
            'activity_since_last_tag', 'pr_to_issue_open_ratio_90d',
            'time_since_last_tag', 'tags_last_180d']:
    pct = feat[col].notna().mean() * 100
    print(f"  {col}: {pct:.1f}% not-null")

# Output columns matching final_commit_level_features.csv schema
OUT_COLS = [
    'hash', 'repo_url', 'commit_datetime', 'y_binary',
    'issue_age_median', 'pr_age_median', 'time_since_last_tag', 'tags_last_180d',
    'pr_count', 'issue_open_at_anchor',
    'activity_since_last_tag', 'pr_to_issue_open_ratio_90d',
    'issue_close_rate_180d', 'pr_merge_or_close_rate_180d',
    'has_release_pressure_180d', 'has_issue_pr_gap',
]
feat_out = feat[[c for c in OUT_COLS if c in feat.columns]]

out_path = 'DATA_FINAL/normals/all/commit_level_features_normal_v2.csv'
feat_out.to_csv(out_path, index=False)
print(f"\n→ {out_path} ({len(feat_out):,} rows)", flush=True)

# ── Rebuild final_commit_level_features_full.csv ─────────────────────────────
print("\nRebuilding final_commit_level_features_full.csv...", flush=True)
vccfc = pd.read_csv('DATA_FINAL/graph_data/final_commit_level_features.csv', low_memory=False)
print(f"  VCC/FC: {len(vccfc):,} rows")

# Align columns
for col in vccfc.columns:
    if col not in feat_out.columns:
        feat_out = feat_out.copy()
        feat_out[col] = np.nan

full = pd.concat([vccfc, feat_out[vccfc.columns]], ignore_index=True)
full_path = 'DATA_FINAL/graph_data/final_commit_level_features_full.csv'
full.to_csv(full_path, index=False)
print(f"→ {full_path} ({len(full):,} rows: {len(vccfc):,} VCC/FC + {len(feat_out):,} normal)", flush=True)

# Validate coverage parity
print("\nCoverage comparison (VCC/FC vs Normal):")
for col in ['issue_close_rate_180d', 'pr_merge_or_close_rate_180d',
            'activity_since_last_tag', 'pr_to_issue_open_ratio_90d',
            'time_since_last_tag']:
    if col in full.columns:
        vcc_pct = full[full['y_binary'] == 1][col].notna().mean() * 100
        nor_pct = full[full['y_binary'] == 0][col].notna().mean() * 100
        print(f"  {col}: VCC={vcc_pct:.0f}%, Normal={nor_pct:.0f}%")

print("\nDone.")
