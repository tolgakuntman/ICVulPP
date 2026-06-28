"""
merge_v2_shards.py — Merge, deduplicate, and quality-check 20 extraction shards
from the VSC v2 normal commit extraction run.

Environment: conda activate icvul++

Usage:
    cd /path/to/ICVul++
    conda run -n "icvul++" python3 scripts/merge_v2_shards.py

Output: data_new/extraction_run_v2/merged/{table_name}.csv
"""

import os
import sys
import random
import warnings
from pathlib import Path
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)

# ---------------------------------------------------------------------------
# Paths — script-location relative, OS-independent.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA         = PROJECT_ROOT / "DATA_FINAL"
RUN_DIR      = DATA / "normals" / "extraction_run"
SHARDS_DIR   = DATA / "normals" / "extraction_shards"
MERGED_DIR   = RUN_DIR / "merged"
NUM_JOBS     = 20

MERGED_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Column spec
# ---------------------------------------------------------------------------
# Drop code columns to avoid multi-GB loads and embedded-newline parsing issues.
DROP_COLS = {
    "file_info_normal_v2":     {"diff", "diff_parsed", "code_after", "code_before"},
    "function_info_normal_v2": {"code", "code_before", "before_change"},
    "hunk_info_normal_v2":     {"code", "before_change"},
}

DEDUP_KEYS = {
    "commit_info_normal_v2":   ["hash"],
    "file_info_normal_v2":     ["hash", "filename"],
    "function_info_normal_v2": ["hash", "name", "filename"],
    "hunk_info_normal_v2":     ["hash", "name", "filename"],
    "ownership_normal_v2":     ["commit_hash", "file_path", "dev_email", "window_days"],
}

TABLE_NAMES = list(DEDUP_KEYS.keys())


# ---------------------------------------------------------------------------
# Helper: read one shard file, dropping code columns
# ---------------------------------------------------------------------------
def read_shard(path: str, table: str) -> pd.DataFrame:
    """Read a single shard CSV, skipping code columns entirely."""
    # First peek at the header to know available columns
    try:
        header_df = pd.read_csv(path, nrows=0)
    except Exception as e:
        print(f"  [WARN] Could not read header of {path}: {e}")
        return pd.DataFrame()

    available_cols = list(header_df.columns)
    drop = DROP_COLS.get(table, set())
    keep_cols = [c for c in available_cols if c not in drop]

    try:
        df = pd.read_csv(
            path,
            usecols=keep_cols,
            low_memory=False,
            on_bad_lines="warn",
        )
    except Exception as e:
        print(f"  [WARN] Failed to read {path}: {e}")
        return pd.DataFrame()

    return df


# ---------------------------------------------------------------------------
# Main merge loop
# ---------------------------------------------------------------------------
summary = {}   # table -> {rows_before, rows_after, columns}

for table in TABLE_NAMES:
    print(f"\n{'='*60}")
    print(f"TABLE: {table}")
    print(f"{'='*60}")

    frames = []
    missing_jobs = []

    for job_id in range(NUM_JOBS):
        job_dir  = os.path.join(RUN_DIR, f"job_{job_id:02d}")
        csv_path = os.path.join(job_dir, f"{table}.csv")

        if not os.path.exists(csv_path):
            missing_jobs.append(job_id)
            continue

        df_shard = read_shard(csv_path, table)
        if df_shard.empty:
            print(f"  [WARN] job_{job_id:02d}: empty or unreadable")
            continue

        frames.append(df_shard)
        sys.stdout.write(f"  job_{job_id:02d}: {len(df_shard):>7,} rows\n")
        sys.stdout.flush()

    if missing_jobs:
        print(f"  [WARN] Missing in jobs: {missing_jobs}")

    if not frames:
        print(f"  [ERROR] No data loaded for {table} — skipping.")
        summary[table] = {"rows_before": 0, "rows_after": 0, "columns": []}
        continue

    # Concatenate
    merged = pd.concat(frames, ignore_index=True)
    rows_before = len(merged)
    print(f"\n  Concatenated: {rows_before:,} rows | cols: {list(merged.columns)}")

    # Deduplicate
    keys = DEDUP_KEYS[table]
    # Only use keys that exist in the merged df
    actual_keys = [k for k in keys if k in merged.columns]
    if len(actual_keys) < len(keys):
        missing_keys = [k for k in keys if k not in merged.columns]
        print(f"  [WARN] Dedup key(s) not found in columns: {missing_keys} — using: {actual_keys}")

    if actual_keys:
        merged = merged.drop_duplicates(subset=actual_keys, keep="first")
    else:
        print(f"  [WARN] No valid dedup keys — skipping dedup for {table}")

    rows_after = len(merged)
    dropped    = rows_before - rows_after
    pct        = dropped / rows_before * 100 if rows_before > 0 else 0
    print(f"  After dedup:  {rows_after:,} rows  (dropped {dropped:,} = {pct:.1f}%)")

    # Write output
    out_path = os.path.join(MERGED_DIR, f"{table}.csv")
    merged.to_csv(out_path, index=False)
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"  Written: {out_path}  ({size_mb:.1f} MB)")

    summary[table] = {
        "rows_before":  rows_before,
        "rows_after":   rows_after,
        "columns":      list(merged.columns),
    }

    # Free memory
    del merged, frames


# ---------------------------------------------------------------------------
# Quality Checks
# ---------------------------------------------------------------------------
print(f"\n\n{'='*60}")
print("QUALITY CHECKS")
print(f"{'='*60}")

# Load the three key tables for cross-checks (no code columns)
print("\nLoading merged tables for QC...")

commit_path   = os.path.join(MERGED_DIR, "commit_info_normal_v2.csv")
file_path     = os.path.join(MERGED_DIR, "file_info_normal_v2.csv")
func_path     = os.path.join(MERGED_DIR, "function_info_normal_v2.csv")

commit_df = pd.read_csv(commit_path, low_memory=False) if os.path.exists(commit_path) else pd.DataFrame()
file_df   = pd.read_csv(file_path,   low_memory=False) if os.path.exists(file_path)   else pd.DataFrame()
func_df   = pd.read_csv(func_path,   low_memory=False) if os.path.exists(func_path)   else pd.DataFrame()

print(f"  commit_info: {len(commit_df):,} rows")
print(f"  file_info:   {len(file_df):,} rows")
print(f"  func_info:   {len(func_df):,} rows")

# --- QC 1: Unique commits per table ---
print(f"\n--- QC 1: Unique commit counts (target ~25,624) ---")
for label, df, col in [
    ("commit_info",   commit_df, "hash"),
    ("file_info",     file_df,   "hash"),
    ("function_info", func_df,   "hash"),
]:
    if df.empty or col not in df.columns:
        print(f"  {label}: N/A")
        continue
    n = df[col].nunique()
    flag = "" if abs(n - 25624) / 25624 < 0.10 else "  [WARN] >10% off target"
    print(f"  {label}: {n:,} unique commits{flag}")

# --- QC 2: Null hash check ---
print(f"\n--- QC 2: Null hash values ---")
for label, df, col in [
    ("commit_info",   commit_df, "hash"),
    ("file_info",     file_df,   "hash"),
    ("function_info", func_df,   "hash"),
]:
    if df.empty or col not in df.columns:
        print(f"  {label}: N/A")
        continue
    n_null = df[col].isna().sum()
    flag = "  [WARN]" if n_null > 0 else ""
    print(f"  {label}: {n_null} null hashes{flag}")

# --- QC 3: Random 20-commit cross-table check ---
print(f"\n--- QC 3: Random 20-commit cross-table verification ---")
if not commit_df.empty and "hash" in commit_df.columns:
    all_hashes = commit_df["hash"].dropna().unique().tolist()
    sample_size = min(20, len(all_hashes))
    random.seed(42)
    sampled = random.sample(all_hashes, sample_size)

    file_hashes = set(file_df["hash"].dropna().unique()) if not file_df.empty else set()
    func_hashes = set(func_df["hash"].dropna().unique()) if not func_df.empty else set()

    missing_file = 0
    missing_func = 0
    for h in sampled:
        has_file = h in file_hashes
        has_func = h in func_hashes
        if not has_file:
            print(f"  [WARN] {h}: no file_info rows")
            missing_file += 1
        if not has_func:
            print(f"  [INFO] {h}: no function_info rows (may be normal — commit might touch no functions)")
            missing_func += 1

    print(f"  Checked {sample_size} random commits:")
    print(f"    Missing file_info:     {missing_file}/{sample_size}")
    print(f"    Missing function_info: {missing_func}/{sample_size} (warn only)")
else:
    print("  [SKIP] commit_info not available")

# --- QC 4: Cross-reference with shard input files ---
print(f"\n--- QC 4: Shard input coverage check ---")
if not commit_df.empty and "hash" in commit_df.columns:
    shard_frames = []
    for i in range(NUM_JOBS):
        sp = os.path.join(SHARDS_DIR, f"shard_{i:02d}_commits.csv")
        if os.path.exists(sp):
            sdf = pd.read_csv(sp, low_memory=False)
            shard_frames.append(sdf)

    if shard_frames:
        all_shards = pd.concat(shard_frames, ignore_index=True)
        # shard files have columns: hash, repo_url
        shard_hashes = set(all_shards["hash"].dropna().unique())
        merged_hashes = set(commit_df["hash"].dropna().unique())

        in_shards_not_merged = shard_hashes - merged_hashes
        in_merged_not_shards = merged_hashes - shard_hashes

        print(f"  Total shard hashes:  {len(shard_hashes):,}")
        print(f"  Total merged hashes: {len(merged_hashes):,}")
        print(f"  In shards but NOT merged: {len(in_shards_not_merged):,} (extraction failures)")
        print(f"  In merged but NOT shards: {len(in_merged_not_shards):,} (unexpected extras)")

        if in_shards_not_merged:
            pct_miss = len(in_shards_not_merged) / len(shard_hashes) * 100
            print(f"  Coverage: {(len(shard_hashes) - len(in_shards_not_merged)) / len(shard_hashes) * 100:.1f}%  ({pct_miss:.1f}% missing)")
    else:
        print("  [WARN] No shard input files found")
else:
    print("  [SKIP] commit_info not available")

# --- QC 5: commit_label sanity check ---
print(f"\n--- QC 5: commit_label = 'normal' sanity check ---")
for label, df in [("file_info", file_df), ("function_info", func_df)]:
    if df.empty or "commit_label" not in df.columns:
        print(f"  {label}: commit_label column absent")
        continue
    vc = df["commit_label"].value_counts()
    unexpected = vc[vc.index != "normal"]
    if not unexpected.empty:
        print(f"  [WARN] {label}: unexpected commit_label values:\n{unexpected.to_string()}")
    else:
        print(f"  {label}: all rows have commit_label='normal'  ({len(df):,} rows)")

# --- QC 6: Top 5 repos by commit count ---
print(f"\n--- QC 6: Top 5 repos by commit count ---")
if not commit_df.empty and "repo_url" in commit_df.columns:
    top5 = commit_df["repo_url"].value_counts().head(5)
    for repo, cnt in top5.items():
        print(f"  {cnt:>5,}  {repo}")
else:
    print("  [SKIP] repo_url column not in commit_info")

# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------
print(f"\n\n{'='*60}")
print("MERGE SUMMARY")
print(f"{'='*60}")
for table, info in summary.items():
    before = info["rows_before"]
    after  = info["rows_after"]
    dropped = before - after
    pct    = dropped / before * 100 if before > 0 else 0
    print(f"\n{table}:")
    print(f"  Rows before dedup: {before:>10,}")
    print(f"  Rows after dedup:  {after:>10,}  (dropped {dropped:,} = {pct:.1f}%)")
    print(f"  Columns kept ({len(info['columns'])}): {info['columns']}")

print(f"\nAll outputs in: {MERGED_DIR}")
print("\nDone.")
