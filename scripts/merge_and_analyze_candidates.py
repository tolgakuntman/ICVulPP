"""
merge_and_analyze_candidates.py
================================
Merges all enumeration candidates from Mac jobs (01-05) and VSC shards (00-19),
deduplicates, and runs a quality analysis before the complexity-matching step.

Environment: icvul++
Usage: conda run -n icvul++ python scripts/merge_and_analyze_candidates.py
"""

import os
import sys
import glob
from pathlib import Path
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Paths — script-location relative, OS-independent.
# ---------------------------------------------------------------------------
BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "DATA_FINAL"
SAMPLING_DIR = DATA / "normals" / "sampling_jobs"
MAC_GLOB = str(SAMPLING_DIR / "mac_run" / "job_*" / "candidates_raw.csv")
VSC_GLOB = str(SAMPLING_DIR / "vsc_run" / "job_*" / "candidates_raw.csv")
OUTPUT      = str(SAMPLING_DIR / "candidates_merged.csv")
COMMIT_INFO = str(DATA / "graph_data" / "commit_info_full.csv")
SAMPLING_DIR.mkdir(parents=True, exist_ok=True)

MATCH_FEATS = [
    "loc_changed",
    "num_files_changed",
    "num_functions_changed",
    "max_function_loc",
    "max_function_complexity",
    "sum_function_complexity",
]

# ---------------------------------------------------------------------------
# Step 1 — Discover files
# ---------------------------------------------------------------------------
def discover_files():
    mac_files = sorted(glob.glob(MAC_GLOB))
    vsc_files = sorted(glob.glob(VSC_GLOB))
    print("=" * 70)
    print("STEP 1 — Candidate files discovered")
    print("=" * 70)
    print(f"\nMac jobs ({len(mac_files)} files):")
    for f in mac_files:
        print(f"  {f}")
    print(f"\nVSC shards ({len(vsc_files)} files):")
    for f in vsc_files:
        print(f"  {f}")
    return mac_files + vsc_files

# ---------------------------------------------------------------------------
# Step 2 — Merge and deduplicate
# ---------------------------------------------------------------------------
def merge_and_dedup(all_files):
    print("\n" + "=" * 70)
    print("STEP 2 — Merge and deduplication")
    print("=" * 70)

    dfs = []
    total_raw = 0
    for f in all_files:
        df = pd.read_csv(f, low_memory=False)
        total_raw += len(df)
        dfs.append(df)
        print(f"  Loaded {len(df):>8,} rows  <- {os.path.relpath(f, BASE)}")

    merged = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal rows before dedup : {total_raw:,}")
    print(f"  (concat sanity check) : {len(merged):,}")

    # Dedup step 1: (hash, repo_url)
    n_before = len(merged)
    merged.drop_duplicates(subset=["hash", "repo_url"], inplace=True)
    n_after_pair = len(merged)
    print(f"\nAfter dedup (hash, repo_url): {n_after_pair:,}  (removed {n_before - n_after_pair:,})")

    # Dedup step 2: hash alone (keep first, which is already (hash,repo) deduped)
    n_before2 = len(merged)
    merged.drop_duplicates(subset=["hash"], inplace=True)
    n_after_hash = len(merged)
    print(f"After dedup (hash only)    : {n_after_hash:,}  (removed {n_before2 - n_after_hash:,})")

    print(f"\nFinal merged pool          : {n_after_hash:,} rows")

    # Save
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    merged.to_csv(OUTPUT, index=False)
    print(f"Saved to: {OUTPUT}")

    return merged

# ---------------------------------------------------------------------------
# Step 3A — Basic stats
# ---------------------------------------------------------------------------
def basic_stats(df):
    print("\n" + "=" * 70)
    print("STEP 3A — Basic stats")
    print("=" * 70)
    print(f"  Total rows          : {len(df):,}")
    print(f"  Distinct hashes     : {df['hash'].nunique():,}")
    print(f"  Distinct repos      : {df['repo_url'].nunique():,}")

    if "author_date" in df.columns:
        dates = pd.to_datetime(df["author_date"], utc=True, errors="coerce")
        print(f"  Date range (author) : {dates.min()} -> {dates.max()}")
    elif "commit_date" in df.columns:
        dates = pd.to_datetime(df["commit_date"], utc=True, errors="coerce")
        print(f"  Date range (commit) : {dates.min()} -> {dates.max()}")
    else:
        print("  Date range          : (no date column found)")

    if "commit_type" in df.columns:
        print(f"\n  commit_type value counts:")
        for v, c in df["commit_type"].value_counts().items():
            print(f"    {v}: {c:,}")

# ---------------------------------------------------------------------------
# Step 3B — 6D feature coverage
# ---------------------------------------------------------------------------
def feature_coverage(df):
    print("\n" + "=" * 70)
    print("STEP 3B — 6D feature coverage")
    print("=" * 70)
    header = f"  {'Feature':<35} {'Null':>8} {'Zero%':>7} {'Min':>10} {'Median':>10} {'Mean':>10} {'Max':>12}"
    print(header)
    print("  " + "-" * 93)
    for feat in MATCH_FEATS:
        if feat not in df.columns:
            print(f"  {feat:<35} MISSING COLUMN")
            continue
        col = pd.to_numeric(df[feat], errors="coerce")
        null_n = col.isna().sum()
        zero_pct = (col == 0).sum() / len(df) * 100
        desc = col.describe()
        print(
            f"  {feat:<35} {null_n:>8,} {zero_pct:>6.1f}% "
            f"{desc['min']:>10.1f} {desc['50%']:>10.1f} "
            f"{desc['mean']:>10.1f} {desc['max']:>12.1f}"
        )

# ---------------------------------------------------------------------------
# Step 3C — VCC repo coverage
# ---------------------------------------------------------------------------
def vcc_coverage(df):
    print("\n" + "=" * 70)
    print("STEP 3C — VCC repo coverage")
    print("=" * 70)

    if not os.path.exists(COMMIT_INFO):
        print(f"  WARNING: commit_info_full.csv not found at {COMMIT_INFO} — skipping VCC check")
        return

    ci = pd.read_csv(COMMIT_INFO, usecols=["hash", "repo_url", "commit_type"], low_memory=False)
    vcc = ci[ci["commit_type"] == "VCC"]
    vcc_repos = set(vcc["repo_url"].dropna().unique())
    cand_repos = set(df["repo_url"].dropna().unique())

    covered = vcc_repos & cand_repos
    uncovered = vcc_repos - cand_repos

    print(f"  VCC commits (total)     : {len(vcc):,}")
    print(f"  Distinct VCC repos      : {len(vcc_repos):,}")
    print(f"  VCC repos with >=1 cand : {len(covered):,} ({100*len(covered)/max(len(vcc_repos),1):.1f}%)")
    print(f"  VCC repos with 0 cands  : {len(uncovered):,} (UNMATCHABLE)")

    if uncovered:
        print(f"\n  Unmatchable repos (first 20):")
        for r in sorted(uncovered)[:20]:
            nvcc = len(vcc[vcc["repo_url"] == r])
            print(f"    [{nvcc} VCCs]  {r}")

# ---------------------------------------------------------------------------
# Step 3D — Candidate distribution per repo
# ---------------------------------------------------------------------------
def repo_distribution(df):
    print("\n" + "=" * 70)
    print("STEP 3D — Candidate distribution per repo")
    print("=" * 70)
    per_repo = df.groupby("repo_url").size().rename("n_candidates")

    bins = [0, 10, 50, 100, 500, float("inf")]
    labels = ["<10", "10-50", "50-100", "100-500", "500+"]
    bucket = pd.cut(per_repo, bins=bins, labels=labels, right=False)
    print("  Histogram (repos by candidate count):")
    for lbl, cnt in bucket.value_counts().sort_index().items():
        print(f"    {lbl:>10}  {cnt:>6,} repos")

    print("\n  Top 10 repos by candidate count:")
    for repo, cnt in per_repo.nlargest(10).items():
        print(f"    {cnt:>8,}  {repo}")

# ---------------------------------------------------------------------------
# Step 3E — Anomaly flags
# ---------------------------------------------------------------------------
def anomaly_flags(df):
    print("\n" + "=" * 70)
    print("STEP 3E — Anomaly flags")
    print("=" * 70)

    feat_cols = [f for f in MATCH_FEATS if f in df.columns]
    feat_df = df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    # All-zero rows across all 6 features
    all_zero_mask = (feat_df == 0).all(axis=1)
    n_all_zero = all_zero_mask.sum()
    print(f"  Rows where ALL 6 features = 0 : {n_all_zero:,} ({100*n_all_zero/len(df):.2f}%)")
    if n_all_zero > 0:
        print("    Sample hashes (up to 5):")
        for h in df.loc[all_zero_mask, "hash"].head(5):
            print(f"      {h}")

    # Repos where num_functions_changed == 0 for ALL candidates
    if "num_functions_changed" in df.columns:
        nfc = pd.to_numeric(df["num_functions_changed"], errors="coerce").fillna(0)
        repo_max_nfc = df.assign(_nfc=nfc).groupby("repo_url")["_nfc"].max()
        zero_func_repos = repo_max_nfc[repo_max_nfc == 0].index.tolist()
        print(f"\n  Repos where max(num_functions_changed)==0 across ALL candidates: {len(zero_func_repos)}")
        for r in zero_func_repos[:10]:
            n = (df["repo_url"] == r).sum()
            print(f"    {n:>6,} candidates  {r}")

    # Negative values (should not exist)
    for feat in feat_cols:
        col = pd.to_numeric(df[feat], errors="coerce")
        n_neg = (col < 0).sum()
        if n_neg > 0:
            print(f"\n  WARNING: {feat} has {n_neg} negative values")

# ---------------------------------------------------------------------------
# GO / NO-GO assessment
# ---------------------------------------------------------------------------
def go_nogo(df):
    print("\n" + "=" * 70)
    print("GO / NO-GO ASSESSMENT")
    print("=" * 70)

    issues = []
    warnings = []

    feat_cols = [f for f in MATCH_FEATS if f in df.columns]
    missing_cols = [f for f in MATCH_FEATS if f not in df.columns]
    if missing_cols:
        issues.append(f"Missing matching columns: {missing_cols}")

    feat_df = df[feat_cols].apply(pd.to_numeric, errors="coerce") if feat_cols else pd.DataFrame()

    # Null check
    for feat in feat_cols:
        null_n = feat_df[feat].isna().sum()
        null_pct = null_n / len(df) * 100
        if null_pct > 5:
            issues.append(f"{feat}: {null_pct:.1f}% nulls (>{5}% threshold)")
        elif null_pct > 1:
            warnings.append(f"{feat}: {null_pct:.1f}% nulls")

    # All-zero rows
    if feat_df.shape[1] == len(MATCH_FEATS):
        all_zero_pct = (feat_df == 0).all(axis=1).sum() / len(df) * 100
        if all_zero_pct > 5:
            issues.append(f"{all_zero_pct:.1f}% rows have all 6 features = 0")
        elif all_zero_pct > 1:
            warnings.append(f"{all_zero_pct:.1f}% rows have all 6 features = 0")

    # Pool size
    if len(df) < 10_000:
        issues.append(f"Pool too small: {len(df):,} rows (need >>10k for 5 matches per VCC)")
    elif len(df) < 50_000:
        warnings.append(f"Pool only {len(df):,} rows — matching may be tight for rare VCC profiles")

    if issues:
        print("\n  VERDICT: NO-GO")
        print("\n  BLOCKERS:")
        for i in issues:
            print(f"    [BLOCK] {i}")
        if warnings:
            print("\n  WARNINGS (non-blocking):")
            for w in warnings:
                print(f"    [WARN]  {w}")
    elif warnings:
        print("\n  VERDICT: GO (with warnings)")
        for w in warnings:
            print(f"    [WARN]  {w}")
    else:
        print("\n  VERDICT: GO — merged pool is ready for the matching step.")

    print("=" * 70)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    all_files = discover_files()
    df = merge_and_dedup(all_files)
    basic_stats(df)
    feature_coverage(df)
    vcc_coverage(df)
    repo_distribution(df)
    anomaly_flags(df)
    go_nogo(df)

if __name__ == "__main__":
    main()
