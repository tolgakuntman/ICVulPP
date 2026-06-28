"""
Developer Experience Merge and Ownership Check
Environment: icvul++ conda environment

Part 1: Check if commit authors/committers appear in ownership table for their commit's files.
Part 2: Merge shards, build developer_info, update graph_ready_sampling_v2.
"""

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

# Paths — script-location relative, OS-independent.
BASE          = Path(__file__).resolve().parents[1]
DATA          = BASE / "DATA_FINAL"
DEV_EXP_RUN   = str(DATA / "dev_exp" / "jobs")
GRAPH_READY   = str(DATA)
OWNERSHIP_CSV = str(DATA / "ownership.csv")
NUM_SHARDS    = 20

# ─────────────────────────────────────────────
# STEP 1: Load all dev_experience shards
# ─────────────────────────────────────────────
print("=== STEP 1: Loading dev_experience shards ===")

# commit_hash -> dict with 'author' and optionally 'committer' email (lowercased)
commit_dev_roles = defaultdict(dict)  # commit_hash -> {role: email_lower}
total_rows = 0
shard_counts = []

for i in range(NUM_SHARDS):
    shard_dir = os.path.join(DEV_EXP_RUN, f"job_{i:02d}")
    fpath = os.path.join(shard_dir, "developer_experience.csv")
    if not os.path.exists(fpath):
        print(f"  WARNING: missing {fpath}")
        shard_counts.append(0)
        continue
    shard_rows = 0
    with open(fpath, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            ch = row['commit_hash'].strip()
            role = row['role'].strip().lower()
            email = row['dev_email'].strip().lower()
            commit_dev_roles[ch][role] = email
            shard_rows += 1
            total_rows += 1
    shard_counts.append(shard_rows)

print(f"  Total rows loaded: {total_rows:,}")
print(f"  Total unique commits: {len(commit_dev_roles):,}")
print(f"  Shard row counts: min={min(shard_counts)}, max={max(shard_counts)}")

# Count commits with committer different from author
commits_with_different_committer = sum(
    1 for roles in commit_dev_roles.values()
    if 'committer' in roles and roles.get('committer') != roles.get('author')
)
print(f"  Commits where committer != author: {commits_with_different_committer:,}")

# ─────────────────────────────────────────────
# STEP 2: Load ownership commit→email mapping
# ─────────────────────────────────────────────
print("\n=== STEP 2: Loading ownership.csv (commit_hash + dev_email columns only) ===")

# commit_hash -> set of dev_email (lowercased)
ownership_emails = defaultdict(set)
ownership_rows = 0
ownership_commits = set()

with open(OWNERSHIP_CSV, newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        ch = row['commit_hash'].strip()
        email = row['dev_email'].strip().lower()
        ownership_emails[ch].add(email)
        ownership_commits.add(ch)
        ownership_rows += 1
        if ownership_rows % 500000 == 0:
            print(f"  ...processed {ownership_rows:,} ownership rows")

print(f"  Ownership rows processed: {ownership_rows:,}")
print(f"  Unique commits in ownership: {len(ownership_commits):,}")

# ─────────────────────────────────────────────
# STEP 3: Per-commit author/committer check
# ─────────────────────────────────────────────
print("\n=== STEP 3: Author/Committer in Ownership Check ===")

total_commits_checked = 0
author_found = 0
committer_found = 0
committer_different_count = 0
committer_different_found = 0
neither_found = 0
not_in_ownership = 0

# For sampling "neither found" cases
neither_samples = []

for ch, roles in commit_dev_roles.items():
    total_commits_checked += 1
    author_email = roles.get('author', '')
    committer_email = roles.get('committer', '')

    owns = ownership_emails.get(ch, set())

    if not owns:
        # commit not in ownership at all
        not_in_ownership += 1
        neither_found += 1
        if len(neither_samples) < 10:
            neither_samples.append({
                'commit': ch,
                'author': author_email,
                'committer': committer_email,
                'reason': 'commit_not_in_ownership'
            })
        continue

    a_found = author_email in owns
    if a_found:
        author_found += 1

    # Committer check — only if different from author
    c_different = committer_email and committer_email != author_email
    if c_different:
        committer_different_count += 1
        if committer_email in owns:
            committer_found += 1
            committer_different_found += 1

    if not a_found:
        neither_found += 1
        if len(neither_samples) < 10:
            neither_samples.append({
                'commit': ch,
                'author': author_email,
                'committer': committer_email,
                'reason': 'email_not_in_ownership_emails',
                'n_ownership_emails': len(owns),
                'sample_ownership': list(owns)[:3]
            })

commits_in_ownership = total_commits_checked - not_in_ownership

print(f"\nTotal commits checked:           {total_commits_checked:,}")
print(f"Commits with ownership data:     {commits_in_ownership:,} ({100*commits_in_ownership/total_commits_checked:.1f}%)")
print(f"Commits with NO ownership data:  {not_in_ownership:,} ({100*not_in_ownership/total_commits_checked:.1f}%)")
print()
print(f"Author email found in ownership: {author_found:,} / {total_commits_checked:,} = {100*author_found/total_commits_checked:.1f}%")
print(f"  (of commits that have ownership: {100*author_found/max(1,commits_in_ownership):.1f}%)")
print()
print(f"Commits where committer != author: {committer_different_count:,}")
if committer_different_count > 0:
    print(f"Committer email found in ownership: {committer_different_found:,} / {committer_different_count:,} = {100*committer_different_found/committer_different_count:.1f}%")
print()
print(f"Commits where author NOT in ownership (NEITHER): {neither_found:,} / {total_commits_checked:,} = {100*neither_found/total_commits_checked:.1f}%")

print("\nSample of commits where author NOT found in ownership:")
for s in neither_samples[:10]:
    print(f"  commit: {s['commit'][:12]}.. | author: {s['author']} | reason: {s['reason']}")
    if 'sample_ownership' in s:
        print(f"    ownership_emails (sample): {s['sample_ownership']}")

# ─────────────────────────────────────────────
# PART 2a: Merge developer_experience.csv
# ─────────────────────────────────────────────
print("\n\n=== PART 2a: Merging developer_experience.csv ===")

all_dev_exp_rows = []
fieldnames_dev_exp = None
seen_dev_exp = set()  # (commit_hash, role)

for i in range(NUM_SHARDS):
    fpath = os.path.join(DEV_EXP_RUN, f"job_{i:02d}", "developer_experience.csv")
    if not os.path.exists(fpath):
        print(f"  WARNING: missing {fpath}")
        continue
    with open(fpath, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if fieldnames_dev_exp is None:
            fieldnames_dev_exp = reader.fieldnames
        for row in reader:
            key = (row['commit_hash'].strip(), row['role'].strip())
            if key not in seen_dev_exp:
                seen_dev_exp.add(key)
                all_dev_exp_rows.append(row)

print(f"  Total rows before dedup: {total_rows:,}")
print(f"  Total rows after dedup:  {len(all_dev_exp_rows):,}")
print(f"  Duplicates removed: {total_rows - len(all_dev_exp_rows):,}")

out_dev_exp = os.path.join(GRAPH_READY, "developer_experience.csv")
with open(out_dev_exp, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames_dev_exp)
    writer.writeheader()
    writer.writerows(all_dev_exp_rows)

print(f"  Written: {out_dev_exp}")
print(f"  Final row count: {len(all_dev_exp_rows):,}")

# ─────────────────────────────────────────────
# PART 2b: Merge commit_author_v2.csv
# ─────────────────────────────────────────────
print("\n=== PART 2b: Merging commit_author_v2.csv ===")

all_ca_rows = []
fieldnames_ca = None
seen_ca = set()  # (commit_hash, role)
ca_total_raw = 0

for i in range(NUM_SHARDS):
    fpath = os.path.join(DEV_EXP_RUN, f"job_{i:02d}", "commit_author_v2.csv")
    if not os.path.exists(fpath):
        print(f"  WARNING: missing {fpath}")
        continue
    with open(fpath, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if fieldnames_ca is None:
            fieldnames_ca = reader.fieldnames
        for row in reader:
            ca_total_raw += 1
            key = (row['commit_hash'].strip(), row['role'].strip())
            if key not in seen_ca:
                seen_ca.add(key)
                all_ca_rows.append(row)

print(f"  Total rows before dedup: {ca_total_raw:,}")
print(f"  Total rows after dedup:  {len(all_ca_rows):,}")
print(f"  Duplicates removed: {ca_total_raw - len(all_ca_rows):,}")

out_ca = os.path.join(GRAPH_READY, "commit_author.csv")
with open(out_ca, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames_ca)
    writer.writeheader()
    writer.writerows(all_ca_rows)

print(f"  Written (REPLACED): {out_ca}")
print(f"  Final row count: {len(all_ca_rows):,}")
print(f"  Fieldnames: {fieldnames_ca}")

# ─────────────────────────────────────────────
# PART 2c: Build developer_info.csv
# ─────────────────────────────────────────────
print("\n=== PART 2c: Building developer_info.csv ===")

from collections import defaultdict

dev_stats = defaultdict(lambda: {
    'total_commits': 0,
    'repos': set(),
    'max_tenure_days': 0.0,
    'max_active_weeks': 0.0
})

for row in all_dev_exp_rows:
    if row['role'].strip().lower() != 'author':
        continue
    email = row['dev_email'].strip().lower()
    dev_stats[email]['total_commits'] += 1
    repo = row.get('repo_url', '').strip()
    if repo:
        dev_stats[email]['repos'].add(repo)

    try:
        tenure = float(row.get('repo_tenure_days', 0) or 0)
        dev_stats[email]['max_tenure_days'] = max(dev_stats[email]['max_tenure_days'], tenure)
    except (ValueError, TypeError):
        pass

    try:
        active_weeks = float(row.get('repo_active_weeks_before', 0) or 0)
        dev_stats[email]['max_active_weeks'] = max(dev_stats[email]['max_active_weeks'], active_weeks)
    except (ValueError, TypeError):
        pass

dev_info_rows = []
for email, stats in dev_stats.items():
    dev_info_rows.append({
        'dev_email': email,
        'total_commits': stats['total_commits'],
        'total_repos': len(stats['repos']),
        'max_tenure_days': stats['max_tenure_days'],
        'max_active_weeks': stats['max_active_weeks']
    })

# Sort for deterministic output
dev_info_rows.sort(key=lambda x: x['dev_email'])

out_dev_info = os.path.join(GRAPH_READY, "developer_info.csv")
di_fieldnames = ['dev_email', 'total_commits', 'total_repos', 'max_tenure_days', 'max_active_weeks']
with open(out_dev_info, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=di_fieldnames)
    writer.writeheader()
    writer.writerows(dev_info_rows)

print(f"  Unique authors (developer nodes): {len(dev_info_rows):,}")
print(f"  Written: {out_dev_info}")

# ─────────────────────────────────────────────
# PART 2d: Quality checks
# ─────────────────────────────────────────────
print("\n=== PART 2d: Quality Checks ===")

EXPECTED_COMMITS = 34397

# Commit coverage from dev_experience
author_commits = set(row['commit_hash'].strip() for row in all_dev_exp_rows if row['role'].strip().lower() == 'author')
print(f"\ndeveloper_experience.csv:")
print(f"  Total rows: {len(all_dev_exp_rows):,}")
print(f"  Author rows: {sum(1 for r in all_dev_exp_rows if r['role'].strip().lower() == 'author'):,}")
print(f"  Committer rows: {sum(1 for r in all_dev_exp_rows if r['role'].strip().lower() == 'committer'):,}")
print(f"  Unique commits (author role): {len(author_commits):,} / {EXPECTED_COMMITS:,} expected = {100*len(author_commits)/EXPECTED_COMMITS:.2f}%")

# Check duplicates
dev_exp_keys = [(r['commit_hash'].strip(), r['role'].strip()) for r in all_dev_exp_rows]
dup_count = len(dev_exp_keys) - len(set(dev_exp_keys))
print(f"  Duplicate (commit_hash, role) pairs: {dup_count}")

# commit_author.csv coverage
ca_commits = set(row['commit_hash'].strip() for row in all_ca_rows)
print(f"\ncommit_author.csv:")
print(f"  Total rows: {len(all_ca_rows):,}")
print(f"  Unique commits: {len(ca_commits):,} / {EXPECTED_COMMITS:,} expected = {100*len(ca_commits)/EXPECTED_COMMITS:.2f}%")
print(f"  Fieldnames: {fieldnames_ca}")
ca_keys = [(r['commit_hash'].strip(), r['role'].strip()) for r in all_ca_rows]
ca_dup_count = len(ca_keys) - len(set(ca_keys))
print(f"  Duplicate (commit_hash, role) pairs: {ca_dup_count}")

# developer_info.csv
print(f"\ndeveloper_info.csv:")
print(f"  Total developer nodes: {len(dev_info_rows):,}")
print(f"  Fields: {di_fieldnames}")
# Spot check
if dev_info_rows:
    sample = dev_info_rows[:3]
    for s in sample:
        print(f"  Sample: {s}")

# Missing commits
missing_from_dev_exp = EXPECTED_COMMITS - len(author_commits)
print(f"\nCommit coverage summary:")
print(f"  Expected: {EXPECTED_COMMITS:,}")
print(f"  Covered (author role): {len(author_commits):,}")
print(f"  Missing: {missing_from_dev_exp:,} ({100*missing_from_dev_exp/EXPECTED_COMMITS:.2f}%)")

print("\n=== ALL DONE ===")
