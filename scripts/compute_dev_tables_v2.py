#!/usr/bin/env python3
"""
compute_dev_tables_v2.py

Compute commit_author and developer_info tables for v2 normal commits (25,624)
and merge them into the graph_ready_sampling_v2 directory.

Environment: conda activate icvul++

Parts:
  A  Build commit_author rows for all v2 normal commits
  B  Compute developer_info for NEW developers (not in developer_info_clean.csv)
  C  Merge into data_new/graph_ready_sampling_v2/commit_author.csv
     and data_new/graph_ready_sampling_v2/developer_info.csv
"""

import csv
import hashlib
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

csv.field_size_limit(sys.maxsize)

# Paths — script-location relative, OS-independent.
BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "DATA_FINAL"

COMMIT_INFO_V2       = str(DATA / "commit_info.csv")
COMMIT_AUTHOR_V2     = str(DATA / "commit_author.csv")
DEVELOPER_INFO_V2    = str(DATA / "developer_info.csv")
DEVELOPER_INFO_CLEAN = str(DATA / "graph_data" / "developer_info_clean.csv")

EMAIL_RE = re.compile(r'<([^>]+)>')


def extract_email(s):
    """Extract email from 'Name <email>' format or return raw string if it contains '@'."""
    if pd.isna(s):
        return None
    m = EMAIL_RE.search(str(s))
    if m:
        return m.group(1).strip().lower()
    s = str(s).strip()
    if '@' in s:
        return s.lower()
    return None


def sha256_email(email):
    """Return SHA-256 hex digest of the email string."""
    return hashlib.sha256(email.encode('utf-8')).hexdigest()


# ---------------------------------------------------------------------------
# Load commit_info — v2 normal commits only
# ---------------------------------------------------------------------------
print("Loading commit_info (v2 normals only)...", flush=True)
ci = pd.read_csv(
    COMMIT_INFO_V2,
    usecols=['hash', 'author', 'committer', 'author_date', 'committer_date', 'commit_label'],
    low_memory=False,
)
normal_ci = ci[ci['commit_label'] == 'normal'].copy()
total_normal = len(normal_ci)
print(f"  Total commits in commit_info: {len(ci):,}", flush=True)
print(f"  v2 normal commits: {total_normal:,}", flush=True)

normal_ci['author_email']    = normal_ci['author'].apply(extract_email)
normal_ci['committer_email'] = normal_ci['committer'].apply(extract_email)
normal_ci['author_date']     = pd.to_datetime(normal_ci['author_date'], utc=True, errors='coerce')
normal_ci['committer_date']  = pd.to_datetime(normal_ci['committer_date'], utc=True, errors='coerce')

# ---------------------------------------------------------------------------
# Part A: Build commit_author rows for v2 normal commits
# ---------------------------------------------------------------------------
print("\n[Part A] Building commit_author rows...", flush=True)

author_rows = (
    normal_ci[['hash', 'author_email']]
    .rename(columns={'hash': 'commit_hash', 'author_email': 'dev_id'})
    .assign(role='author')
)

committer_rows = (
    normal_ci[['hash', 'committer_email']]
    .rename(columns={'hash': 'commit_hash', 'committer_email': 'dev_id'})
    .assign(role='committer')
)

ca_normal = pd.concat([author_rows, committer_rows], ignore_index=True)
ca_normal = ca_normal.dropna(subset=['dev_id'])
ca_normal = ca_normal.drop_duplicates()

# Drop committer rows where committer == author for the same commit
pivot = (
    ca_normal
    .pivot_table(index='commit_hash', columns='role', values='dev_id', aggfunc='first')
    .reset_index()
)
if 'author' in pivot.columns and 'committer' in pivot.columns:
    same_hashes = set(pivot[pivot['author'] == pivot['committer']]['commit_hash'])
    ca_normal = ca_normal[
        ~((ca_normal['commit_hash'].isin(same_hashes)) & (ca_normal['role'] == 'committer'))
    ]

ca_normal = ca_normal[['commit_hash', 'role', 'dev_id']].copy()
print(f"  commit_author rows generated for v2 normals: {len(ca_normal):,}", flush=True)
print(f"  Unique v2 normal commits with author entry: {ca_normal['commit_hash'].nunique():,}", flush=True)

# ---------------------------------------------------------------------------
# Part B: Developer info for NEW developers
# ---------------------------------------------------------------------------
print("\n[Part B] Computing developer_info for new developers...", flush=True)

dev_info_clean = pd.read_csv(DEVELOPER_INFO_CLEAN, low_memory=False)
known_devs = set(dev_info_clean['dev_id'].dropna().str.lower())
print(f"  Known developers in developer_info_clean: {len(known_devs):,}", flush=True)

all_emails_in_normals = (
    set(normal_ci['author_email'].dropna().str.lower()) |
    set(normal_ci['committer_email'].dropna().str.lower())
)
new_emails = all_emails_in_normals - known_devs
print(f"  New developers (not in developer_info_clean): {len(new_emails):,}", flush=True)

rows = []
for i, dev_email in enumerate(sorted(new_emails)):
    author_mask    = normal_ci['author_email'].str.lower() == dev_email
    committer_mask = (
        (normal_ci['committer_email'].str.lower() == dev_email) & ~author_mask
    )

    author_commits  = normal_ci[author_mask]
    committer_only  = normal_ci[committer_mask]

    # first_seen_at
    dates = (
        author_commits['author_date'].dropna().tolist() +
        committer_only['committer_date'].dropna().tolist()
    )
    first_seen = str(min(dates)) if dates else None

    # active_weeks
    if len(author_commits) > 0:
        cal = author_commits['author_date'].dropna().dt.isocalendar()
        active_weeks = (cal['year'].astype(str) + '-W' + cal['week'].astype(str)).nunique()
    else:
        active_weeks = 0

    rows.append({
        'dev_id':               dev_email,
        'dev_id_type':          'email',
        'first_seen_at':        first_seen,
        'total_commits':        len(author_commits),
        'active_weeks':         active_weeks,
        'commits_as_committer': len(committer_only),
        'total_issues':         0,
        'total_pull_requests':  0,
        'dev_id_sha256_email':  sha256_email(dev_email),
    })

    if (i + 1) % 500 == 0:
        print(f"  {i+1:,}/{len(new_emails):,} developers processed", flush=True)

new_devs_df = pd.DataFrame(rows)
print(f"  New developer rows computed: {len(new_devs_df):,}", flush=True)

# ---------------------------------------------------------------------------
# Part C: Merge into graph_ready_sampling_v2 files
# ---------------------------------------------------------------------------
print("\n[Part C] Merging into graph_ready_sampling_v2...", flush=True)

# --- commit_author ---
existing_ca = pd.read_csv(COMMIT_AUTHOR_V2, low_memory=False)
print(f"  Existing commit_author.csv: {len(existing_ca):,} rows", flush=True)

# Identify VCC/FC hashes to keep from existing (drop existing normal rows, replace with full set)
vcc_fc_hashes = set(ci[ci['commit_label'].isin(['VCC', 'FC'])]['hash'])
ca_vcc_fc = existing_ca[existing_ca['commit_hash'].isin(vcc_fc_hashes)].copy()

final_ca = pd.concat([ca_vcc_fc, ca_normal], ignore_index=True)
final_ca = final_ca.drop_duplicates(subset=['commit_hash', 'role', 'dev_id'])
final_ca.to_csv(COMMIT_AUTHOR_V2, index=False)
print(f"  Written commit_author.csv: {len(final_ca):,} rows", flush=True)

# --- developer_info ---
existing_di = pd.read_csv(DEVELOPER_INFO_V2, low_memory=False)
print(f"  Existing developer_info.csv: {len(existing_di):,} rows", flush=True)

# Align columns of new_devs_df to existing_di
for col in existing_di.columns:
    if col not in new_devs_df.columns:
        new_devs_df[col] = np.nan

existing_dev_ids = set(existing_di['dev_id'].dropna().str.lower())
truly_new = new_devs_df[~new_devs_df['dev_id'].str.lower().isin(existing_dev_ids)]
print(f"  Truly new devs not in existing developer_info.csv: {len(truly_new):,}", flush=True)

final_di = pd.concat(
    [existing_di, truly_new[existing_di.columns]],
    ignore_index=True
)
final_di = final_di.drop_duplicates(subset=['dev_id'])
final_di.to_csv(DEVELOPER_INFO_V2, index=False)
print(f"  Written developer_info.csv: {len(final_di):,} rows", flush=True)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "="*60, flush=True)
print("SUMMARY", flush=True)
print("="*60, flush=True)
print(f"  Total v2 normal commits processed           : {total_normal:,}", flush=True)
print(f"  commit_author rows generated (v2 normals)   : {len(ca_normal):,}", flush=True)
print(f"  New developers discovered                    : {len(new_emails):,}", flush=True)
print(f"  Final commit_author.csv row count           : {len(final_ca):,}", flush=True)
print(f"  Final developer_info.csv row count          : {len(final_di):,}", flush=True)

# Coverage checks
all_ci_hashes    = set(ci['hash'])
normal_hashes    = set(ci[ci['commit_label'] == 'normal']['hash'])
covered_normals  = set(final_ca[final_ca['commit_hash'].isin(normal_hashes)]['commit_hash'])
covered_all      = set(final_ca['commit_hash']) & all_ci_hashes

print(f"\n  Coverage — v2 normal commits with commit_author: "
      f"{len(covered_normals):,}/{total_normal:,} "
      f"({100*len(covered_normals)/total_normal:.1f}%)", flush=True)
print(f"  Coverage — all 34,397 commits with commit_author: "
      f"{len(covered_all):,}/{len(all_ci_hashes):,} "
      f"({100*len(covered_all)/len(all_ci_hashes):.1f}%)", flush=True)

print(f"\n  NOTE: {total_normal - len(covered_normals):,} v2 normal commits ({100*(total_normal - len(covered_normals))/total_normal:.1f}%) "
      f"have NO commit_author entry.", flush=True)
print("  ROOT CAUSE: the v2 shard extraction (sample_matched_normals.py in thesis/) stored", flush=True)
print("  commit.author.name (display names) instead of commit.author.email.", flush=True)
print("  The extract_email() function returns None for display-name-only strings.", flush=True)
print("  To fix: re-run the shard extraction with commit.author.email, OR", flush=True)
print("  do a targeted git-clone pass to fetch author emails for these 24,368 commits.", flush=True)
print("Done.", flush=True)
