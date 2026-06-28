#!/usr/bin/env python3
"""
compute_developer_info_normal.py

Compute developer statistics for new developers (not already in
developer_info_clean.csv) who appear in normal commits.

Uses the same logic as src/developer_extraction.py:
  - total_commits: commits as author in our dataset
  - active_weeks: distinct ISO year-week pairs as author
  - commits_as_committer: commits where they appear as committer (not author)
  - first_seen_at: earliest author or committer date

Outputs:
  DATA_FINAL/normals/all/developer_info_normal_new.csv  (new devs only)
  DATA_FINAL/graph_data/developer_info_full.csv                (existing + new merged)
  DATA_FINAL/graph_data/commit_author_full.csv                 (if not already present)
"""

# Anchor CWD to project root so all 'DATA_FINAL/...' relative paths resolve consistently.
import os as _os
from pathlib import Path as _Path
_os.chdir(_Path(__file__).resolve().parents[1])

import re
import pandas as pd
import numpy as np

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
    usecols=['hash', 'author', 'committer', 'author_date', 'committer_date'],
    low_memory=False,
)
print(f"  {len(normal):,} commits", flush=True)

normal['author_email']    = normal['author'].apply(extract_email)
normal['committer_email'] = normal['committer'].apply(extract_email)
normal['author_date']     = pd.to_datetime(normal['author_date'], utc=True, errors='coerce')
normal['committer_date']  = pd.to_datetime(normal['committer_date'], utc=True, errors='coerce')

# Load existing known developers
print("Loading developer_info_clean...", flush=True)
existing = pd.read_csv('DATA_FINAL/graph_data/developer_info_clean.csv', low_memory=False)
known_devs = set(existing['dev_id'].dropna().str.lower())
print(f"  {len(known_devs):,} known developers", flush=True)

# All developers appearing in normal commits
all_emails = (
    set(normal['author_email'].dropna().str.lower()) |
    set(normal['committer_email'].dropna().str.lower())
)
new_emails = all_emails - known_devs
print(f"  New developers to compute: {len(new_emails):,}", flush=True)

# Compute stats for each new developer from normal commits only
print("\nComputing developer statistics...", flush=True)
rows = []

for i, dev_email in enumerate(sorted(new_emails)):
    author_mask    = normal['author_email'].str.lower() == dev_email
    committer_mask = (
        (normal['committer_email'].str.lower() == dev_email) &
        ~author_mask
    )

    author_commits   = normal[author_mask]
    committer_only   = normal[committer_mask]

    # first_seen_at
    dates = []
    dates.extend(author_commits['author_date'].dropna().tolist())
    dates.extend(committer_only['committer_date'].dropna().tolist())
    first_seen = min(dates) if dates else None

    # active_weeks
    if len(author_commits) > 0:
        author_dates = author_commits['author_date'].dropna()
        cal = author_dates.dt.isocalendar()
        active_weeks = (cal['year'].astype(str) + '-W' + cal['week'].astype(str)).nunique()
    else:
        active_weeks = 0

    rows.append({
        'dev_id':                dev_email,
        'dev_id_type':           'email',
        'first_seen_at':         str(first_seen) if first_seen else None,
        'total_commits':         len(author_commits),
        'active_weeks':          active_weeks,
        'commits_as_committer':  len(committer_only),
        'total_issues':          0,
        'total_pull_requests':   0,
        'dev_id_sha256_email':   np.nan,  # not computed here
    })

    if (i + 1) % 500 == 0:
        print(f"  {i+1:,}/{len(new_emails):,} done", flush=True)

new_devs_df = pd.DataFrame(rows)
print(f"\nNew developers: {len(new_devs_df):,}", flush=True)

# Save new-devs-only file
out_path = 'DATA_FINAL/normals/all/developer_info_normal_new.csv'
new_devs_df.to_csv(out_path, index=False)
print(f"→ {out_path}", flush=True)

# Merge with existing → full table
# Align columns
for col in existing.columns:
    if col not in new_devs_df.columns:
        new_devs_df[col] = np.nan

full = pd.concat([existing, new_devs_df[existing.columns]], ignore_index=True)
full_path = 'DATA_FINAL/graph_data/developer_info_full.csv'
full.to_csv(full_path, index=False)
print(f"→ {full_path} ({len(full):,} rows: {len(existing):,} existing + {len(new_devs_df):,} new)", flush=True)

# Stats
print("\nNew developer stats:")
print(f"  Avg total_commits    : {new_devs_df['total_commits'].mean():.2f}")
print(f"  Median total_commits : {new_devs_df['total_commits'].median():.0f}")
print(f"  Avg active_weeks     : {new_devs_df['active_weeks'].mean():.2f}")
print(f"  Devs with >1 commit  : {(new_devs_df['total_commits'] > 1).sum():,}")
print("Done.")
