#!/usr/bin/env python3
"""
merge_to_graph_ready_v2.py
==========================
Merges VCC/FC tables with normal v2 extraction outputs into a single
graph_ready_sampling_v2 folder for downstream GNN training.

Environment: icvul++
Usage:
    conda activate icvul++
    python scripts/merge_to_graph_ready_v2.py

Output: data_new/graph_ready_sampling_v2/
Tables produced:
  - commit_info.csv
  - function_info.csv       (ALL columns including code, code_before, before_change)
  - hunk_info.csv           (ALL columns including code, before_change)
  - file_info.csv           (code columns dropped: diff, diff_parsed, code_after, code_before)
  - ownership.csv
  - commit_author.csv
  - developer_info.csv

Schema notes:
  - function_info: normal shards have loc_before/complexity_before/tokens_before;
    VCC/FC table does not — these cols will be NaN for VCC/FC rows.
  - hunk_info: normal shards use 'commit_type'; VCC/FC uses 'commit_label'.
    We rename normal 'commit_type' -> 'commit_label' for consistency.
  - developer_info for normal v2: the v2 extraction is a fresh per-repo extraction,
    NOT a resample from v1's 31,513 pool. Only ~5% of v2 hashes overlap with v1.
    dev_ids referenced by v2 commit_author entries must be resolved from
    developer_info_full.csv + developer_info_normal_new.csv.
    WARNING: ~95% of v2 commits have NO commit_author entries (fresh extractions
    not covered by v1 developer extraction). commit_author.csv will only cover
    the ~5% overlap.
"""

import csv
import os
import sys
import pandas as pd

# Increase CSV field size limit for large code fields
csv.field_size_limit(sys.maxsize)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = "/Users/tolgakuntman/Desktop/groupt/master thesis/ICVul++"
OUT_DIR = os.path.join(BASE, "data_new", "graph_ready_sampling_v2")
os.makedirs(OUT_DIR, exist_ok=True)

# VCC/FC sources
VCCFC_COMMIT_INFO   = os.path.join(BASE, "data/graph_data/commit_info.csv")
VCCFC_FUNCTION_INFO = os.path.join(BASE, "data_new/processed_v4_fixed/function_info_v4_merged.csv")
VCCFC_HUNK_INFO     = os.path.join(BASE, "data_new/processed_v4_fixed/hunk_info_v4_merged.csv")
VCCFC_FILE_INFO     = os.path.join(BASE, "data_new/processed_v4_fixed/file_info_v4_merged.csv")
VCCFC_OWNERSHIP     = os.path.join(BASE, "data/graph_data/ownership_window.csv")
VCCFC_COMMIT_AUTHOR = os.path.join(BASE, "data/graph_data/commit_author_clean.csv")
VCCFC_DEV_INFO      = os.path.join(BASE, "data/graph_data/developer_info_clean.csv")

# Normal v2 merged sources
V2_MERGED           = os.path.join(BASE, "data_new/extraction_run_v2/merged")
V2_COMMIT_INFO      = os.path.join(V2_MERGED, "commit_info_normal_v2.csv")
V2_FILE_INFO        = os.path.join(V2_MERGED, "file_info_normal_v2.csv")
V2_OWNERSHIP        = os.path.join(V2_MERGED, "ownership_normal_v2.csv")

# Normal v2 raw shards (for function_info and hunk_info — merged strips code cols)
V2_SHARD_DIR        = os.path.join(BASE, "data_new/extraction_run_v2")
N_SHARDS            = 20

# Normal v1 developer tables (partial coverage for v2)
V1_COMMIT_AUTHOR    = os.path.join(BASE, "data/normal_commits_all/commit_author_normal.csv")
V1_DEV_INFO_NEW     = os.path.join(BASE, "data/normal_commits_all/developer_info_normal_new.csv")
DEV_INFO_FULL       = os.path.join(BASE, "data/graph_data/developer_info_full.csv")

# ---------------------------------------------------------------------------
# Summary tracking
# ---------------------------------------------------------------------------
summary_rows = []

def log_summary(table, vccfc_rows, normal_rows, combined_before_dedup, combined_after_dedup, note=""):
    summary_rows.append({
        "table": table,
        "vccfc_rows": vccfc_rows,
        "normal_v2_rows": normal_rows,
        "combined_before_dedup": combined_before_dedup,
        "combined_after_dedup": combined_after_dedup,
        "note": note,
    })
    print(f"  {table}: VCC/FC={vccfc_rows}, normal_v2={normal_rows}, "
          f"pre-dedup={combined_before_dedup}, post-dedup={combined_after_dedup}"
          + (f"  [{note}]" if note else ""))


# ===========================================================================
# a) commit_info.csv
# ===========================================================================
print("\n[a] commit_info.csv")
df_vccfc = pd.read_csv(VCCFC_COMMIT_INFO)
# Rename commit_type->commit_label if present in VCC/FC (it uses 'commit_type')
if "commit_type" in df_vccfc.columns and "commit_label" not in df_vccfc.columns:
    df_vccfc = df_vccfc.rename(columns={"commit_type": "commit_label"})
elif "commit_type" in df_vccfc.columns:
    pass  # keep as-is

df_norm = pd.read_csv(V2_COMMIT_INFO)
# Normal v2 has 'commit_type' column — rename to commit_label for consistency
if "commit_type" in df_norm.columns and "commit_label" not in df_norm.columns:
    df_norm = df_norm.rename(columns={"commit_type": "commit_label"})

n_vccfc = len(df_vccfc)
n_norm  = len(df_norm)
df_combined = pd.concat([df_vccfc, df_norm], ignore_index=True, sort=False)
n_pre = len(df_combined)
df_combined = df_combined.drop_duplicates(subset=["hash"])
n_post = len(df_combined)

out_path = os.path.join(OUT_DIR, "commit_info.csv")
df_combined.to_csv(out_path, index=False)
log_summary("commit_info", n_vccfc, n_norm, n_pre, n_post)
print(f"  -> saved to {out_path}")


# ===========================================================================
# b) function_info.csv — ALL columns, re-merge from raw shards
# ===========================================================================
print("\n[b] function_info.csv (re-merging from raw shards to preserve code cols)")

shard_dfs = []
for i in range(N_SHARDS):
    shard_path = os.path.join(V2_SHARD_DIR, f"job_{i:02d}", "function_info_normal_v2.csv")
    if not os.path.exists(shard_path):
        print(f"  WARNING: shard not found: {shard_path}")
        continue
    try:
        df_s = pd.read_csv(shard_path, low_memory=False)
        shard_dfs.append(df_s)
    except Exception as e:
        print(f"  WARNING: could not read {shard_path}: {e}")

if shard_dfs:
    df_norm_func = pd.concat(shard_dfs, ignore_index=True, sort=False)
    print(f"  Normal function_info shards concatenated: {len(df_norm_func)} rows")
    # Rename commit_type -> commit_label if needed
    if "commit_type" in df_norm_func.columns and "commit_label" not in df_norm_func.columns:
        df_norm_func = df_norm_func.rename(columns={"commit_type": "commit_label"})
    # Dedup shard level
    before_shard_dedup = len(df_norm_func)
    df_norm_func = df_norm_func.drop_duplicates(subset=["hash", "name", "filename"])
    print(f"  After shard-level dedup: {len(df_norm_func)} rows (removed {before_shard_dedup - len(df_norm_func)})")
else:
    print("  ERROR: no shard files found for function_info")
    df_norm_func = pd.DataFrame()

df_vccfc_func = pd.read_csv(VCCFC_FUNCTION_INFO, low_memory=False)
# VCC/FC function_info lacks loc_before/complexity_before/tokens_before — present in normals
# These will naturally be NaN for VCC/FC rows when concat with sort=False
n_vccfc_f = len(df_vccfc_func)
n_norm_f  = len(df_norm_func)

df_combined_func = pd.concat([df_vccfc_func, df_norm_func], ignore_index=True, sort=False)
n_pre_f = len(df_combined_func)
df_combined_func = df_combined_func.drop_duplicates(subset=["hash", "name", "filename"])
n_post_f = len(df_combined_func)

out_path = os.path.join(OUT_DIR, "function_info.csv")
df_combined_func.to_csv(out_path, index=False)
log_summary("function_info", n_vccfc_f, n_norm_f, n_pre_f, n_post_f,
            note="VCC/FC lacks loc_before/complexity_before/tokens_before (NaN for those rows)")
print(f"  -> saved to {out_path}")

# Free memory
del df_combined_func, df_vccfc_func, df_norm_func, shard_dfs


# ===========================================================================
# c) hunk_info.csv — ALL columns, re-merge from raw shards
# ===========================================================================
print("\n[c] hunk_info.csv (re-merging from raw shards to preserve code cols)")

shard_dfs_h = []
for i in range(N_SHARDS):
    shard_path = os.path.join(V2_SHARD_DIR, f"job_{i:02d}", "hunk_info_normal_v2.csv")
    if not os.path.exists(shard_path):
        print(f"  WARNING: shard not found: {shard_path}")
        continue
    try:
        df_s = pd.read_csv(shard_path, low_memory=False)
        shard_dfs_h.append(df_s)
    except Exception as e:
        print(f"  WARNING: could not read {shard_path}: {e}")

if shard_dfs_h:
    df_norm_hunk = pd.concat(shard_dfs_h, ignore_index=True, sort=False)
    print(f"  Normal hunk_info shards concatenated: {len(df_norm_hunk)} rows")
    # Rename commit_type -> commit_label for consistency with VCC/FC
    if "commit_type" in df_norm_hunk.columns and "commit_label" not in df_norm_hunk.columns:
        df_norm_hunk = df_norm_hunk.rename(columns={"commit_type": "commit_label"})
    elif "commit_type" in df_norm_hunk.columns and "commit_label" in df_norm_hunk.columns:
        df_norm_hunk = df_norm_hunk.drop(columns=["commit_type"])
    before_shard_dedup = len(df_norm_hunk)
    df_norm_hunk = df_norm_hunk.drop_duplicates(subset=["hash", "name", "filename"])
    print(f"  After shard-level dedup: {len(df_norm_hunk)} rows (removed {before_shard_dedup - len(df_norm_hunk)})")
else:
    print("  ERROR: no shard files found for hunk_info")
    df_norm_hunk = pd.DataFrame()

df_vccfc_hunk = pd.read_csv(VCCFC_HUNK_INFO, low_memory=False)
# VCC/FC hunk_info uses 'commit_label' — check and align
if "commit_label" not in df_vccfc_hunk.columns and "commit_type" in df_vccfc_hunk.columns:
    df_vccfc_hunk = df_vccfc_hunk.rename(columns={"commit_type": "commit_label"})

n_vccfc_h = len(df_vccfc_hunk)
n_norm_h  = len(df_norm_hunk)

df_combined_hunk = pd.concat([df_vccfc_hunk, df_norm_hunk], ignore_index=True, sort=False)
n_pre_h = len(df_combined_hunk)
df_combined_hunk = df_combined_hunk.drop_duplicates(subset=["hash", "name", "filename"])
n_post_h = len(df_combined_hunk)

out_path = os.path.join(OUT_DIR, "hunk_info.csv")
df_combined_hunk.to_csv(out_path, index=False)
log_summary("hunk_info", n_vccfc_h, n_norm_h, n_pre_h, n_post_h,
            note="normal shard 'commit_type' renamed to 'commit_label'")
print(f"  -> saved to {out_path}")

del df_combined_hunk, df_vccfc_hunk, df_norm_hunk, shard_dfs_h


# ===========================================================================
# d) file_info.csv — DROP code columns, use chunked read for 1.9 GB VCC/FC
# ===========================================================================
print("\n[d] file_info.csv (chunked read, dropping code columns)")

CODE_COLS = {"diff", "diff_parsed", "code_after", "code_before"}

# Determine usecols from header
with open(VCCFC_FILE_INFO, newline="", encoding="utf-8", errors="replace") as f:
    reader = csv.reader(f)
    all_cols = next(reader)
keep_cols = [c for c in all_cols if c not in CODE_COLS]
print(f"  VCC/FC file_info: keeping {len(keep_cols)} cols, dropping {len(all_cols) - len(keep_cols)} code cols")

chunk_size = 100_000
vccfc_chunks = []
vccfc_rows_total = 0
for chunk in pd.read_csv(VCCFC_FILE_INFO, usecols=keep_cols, chunksize=chunk_size, low_memory=False):
    vccfc_rows_total += len(chunk)
    vccfc_chunks.append(chunk)
df_vccfc_file = pd.concat(vccfc_chunks, ignore_index=True)
del vccfc_chunks
print(f"  VCC/FC file_info loaded: {vccfc_rows_total} rows")

# Normal v2 merged file_info already has code stripped
df_norm_file = pd.read_csv(V2_FILE_INFO, low_memory=False)
# Drop code cols if any still present (defensive)
norm_code_present = [c for c in CODE_COLS if c in df_norm_file.columns]
if norm_code_present:
    df_norm_file = df_norm_file.drop(columns=norm_code_present)
    print(f"  Dropped residual code cols from normal v2 file_info: {norm_code_present}")

# Rename commit_type->commit_label if needed
if "commit_type" in df_norm_file.columns and "commit_label" not in df_norm_file.columns:
    df_norm_file = df_norm_file.rename(columns={"commit_type": "commit_label"})

n_vccfc_fi = vccfc_rows_total
n_norm_fi  = len(df_norm_file)

df_combined_file = pd.concat([df_vccfc_file, df_norm_file], ignore_index=True, sort=False)
n_pre_fi = len(df_combined_file)
df_combined_file = df_combined_file.drop_duplicates(subset=["hash", "filename"])
n_post_fi = len(df_combined_file)

out_path = os.path.join(OUT_DIR, "file_info.csv")
df_combined_file.to_csv(out_path, index=False)
log_summary("file_info", n_vccfc_fi, n_norm_fi, n_pre_fi, n_post_fi,
            note="code cols dropped (diff, diff_parsed, code_after, code_before)")
print(f"  -> saved to {out_path}")

del df_combined_file, df_vccfc_file, df_norm_file


# ===========================================================================
# e) ownership.csv
# ===========================================================================
print("\n[e] ownership.csv")

df_vccfc_own = pd.read_csv(VCCFC_OWNERSHIP, low_memory=False)
df_norm_own  = pd.read_csv(V2_OWNERSHIP,    low_memory=False)

# Check column alignment
vccfc_own_cols = set(df_vccfc_own.columns)
norm_own_cols  = set(df_norm_own.columns)
only_vccfc = vccfc_own_cols - norm_own_cols
only_norm  = norm_own_cols  - vccfc_own_cols
if only_vccfc or only_norm:
    print(f"  WARN: col mismatch — only in VCC/FC: {only_vccfc}; only in normal: {only_norm}")

# Rename commit_type->commit_label if needed
if "commit_type" in df_norm_own.columns and "commit_label" not in df_norm_own.columns:
    df_norm_own = df_norm_own.rename(columns={"commit_type": "commit_label"})

n_vccfc_o = len(df_vccfc_own)
n_norm_o  = len(df_norm_own)

df_combined_own = pd.concat([df_vccfc_own, df_norm_own], ignore_index=True, sort=False)
n_pre_o = len(df_combined_own)

# Dedup key: (commit_hash/hash, file_path/filename, dev_id, window_days)
# Detect which commit key column is present
if "commit_hash" in df_combined_own.columns:
    commit_key = "commit_hash"
elif "hash" in df_combined_own.columns:
    commit_key = "hash"
else:
    commit_key = df_combined_own.columns[0]
    print(f"  WARN: using '{commit_key}' as commit key for ownership dedup")

# Detect file key
if "file_path" in df_combined_own.columns:
    file_key = "file_path"
elif "filename" in df_combined_own.columns:
    file_key = "filename"
else:
    file_key = None

dedup_keys = [commit_key, file_key, "dev_id", "window_days"] if file_key else [commit_key, "dev_id", "window_days"]
dedup_keys = [k for k in dedup_keys if k in df_combined_own.columns]
df_combined_own = df_combined_own.drop_duplicates(subset=dedup_keys)
n_post_o = len(df_combined_own)

out_path = os.path.join(OUT_DIR, "ownership.csv")
df_combined_own.to_csv(out_path, index=False)
log_summary("ownership", n_vccfc_o, n_norm_o, n_pre_o, n_post_o,
            note=f"dedup on {dedup_keys}")
print(f"  -> saved to {out_path}")

del df_combined_own, df_vccfc_own, df_norm_own


# ===========================================================================
# f) commit_author.csv
# ===========================================================================
print("\n[f] commit_author.csv")

# Load v2 normal commit hashes
v2_hashes = set(
    pd.read_csv(V2_COMMIT_INFO, usecols=["hash"])["hash"].dropna()
)
print(f"  V2 normal commits: {len(v2_hashes)}")

df_vccfc_ca = pd.read_csv(VCCFC_COMMIT_AUTHOR)
# Normalize column names (may be commit_hash or hash)
if "hash" in df_vccfc_ca.columns and "commit_hash" not in df_vccfc_ca.columns:
    df_vccfc_ca = df_vccfc_ca.rename(columns={"hash": "commit_hash"})

df_norm_ca = pd.read_csv(V1_COMMIT_AUTHOR)
# Filter to only v2 hashes
df_norm_ca_v2 = df_norm_ca[df_norm_ca["commit_hash"].isin(v2_hashes)].copy()
n_covered = df_norm_ca_v2["commit_hash"].nunique()
n_missing = len(v2_hashes) - n_covered
print(f"  COVERAGE: {n_covered}/{len(v2_hashes)} v2 normal commits have commit_author entries ({n_covered/len(v2_hashes)*100:.1f}%)")
print(f"  WARNING: {n_missing} v2 normal commits ({n_missing/len(v2_hashes)*100:.1f}%) have NO commit_author entries")
print(f"    Reason: v2 is a fresh extraction from repos, not a resample of v1's 31,513 pool.")
print(f"    Developer extraction was only done for v1's pool. These commits have no developer data.")

n_vccfc_ca = len(df_vccfc_ca)
n_norm_ca  = len(df_norm_ca_v2)

df_combined_ca = pd.concat([df_vccfc_ca, df_norm_ca_v2], ignore_index=True, sort=False)
n_pre_ca = len(df_combined_ca)
df_combined_ca = df_combined_ca.drop_duplicates(subset=["commit_hash", "role", "dev_id"])
n_post_ca = len(df_combined_ca)

out_path = os.path.join(OUT_DIR, "commit_author.csv")
df_combined_ca.to_csv(out_path, index=False)
log_summary("commit_author", n_vccfc_ca, n_norm_ca, n_pre_ca, n_post_ca,
            note=f"WARNING: only {n_covered}/{len(v2_hashes)} v2 commits covered ({n_covered/len(v2_hashes)*100:.1f}%)")
print(f"  -> saved to {out_path}")


# ===========================================================================
# g) developer_info.csv
# ===========================================================================
print("\n[g] developer_info.csv")

# Collect all dev_ids referenced in the combined commit_author
all_devids = set(df_combined_ca["dev_id"].dropna())
print(f"  Total unique dev_ids in commit_author: {len(all_devids)}")

df_vccfc_dev = pd.read_csv(VCCFC_DEV_INFO)
if "dev_id" not in df_vccfc_dev.columns:
    df_vccfc_dev.columns = ["dev_id"] + list(df_vccfc_dev.columns[1:])

df_norm_dev_new = pd.read_csv(V1_DEV_INFO_NEW)
if "dev_id" not in df_norm_dev_new.columns:
    df_norm_dev_new.columns = ["dev_id"] + list(df_norm_dev_new.columns[1:])

# Union of VCC/FC developer_info_clean + developer_info_normal_new
df_dev_combined = pd.concat([df_vccfc_dev, df_norm_dev_new], ignore_index=True, sort=False)
df_dev_combined = df_dev_combined.drop_duplicates(subset=["dev_id"])

covered_devids = set(df_dev_combined["dev_id"].dropna())
missing_devids = all_devids - covered_devids
print(f"  dev_ids covered by clean+new tables: {len(all_devids & covered_devids)}")
print(f"  dev_ids missing: {len(missing_devids)}")

if missing_devids:
    print(f"  Checking developer_info_full.csv for {len(missing_devids)} missing dev_ids...")
    df_dev_full = pd.read_csv(DEV_INFO_FULL)
    df_missing_from_full = df_dev_full[df_dev_full["dev_id"].isin(missing_devids)]
    still_missing = missing_devids - set(df_missing_from_full["dev_id"].dropna())
    print(f"  Found in developer_info_full: {len(df_missing_from_full)}")
    print(f"  Still missing after checking full: {len(still_missing)}")
    if len(still_missing) > 0:
        print(f"  WARNING: {len(still_missing)} dev_ids not found in any developer table: {list(still_missing)[:10]}")
    # Add the recovered rows
    df_dev_combined = pd.concat([df_dev_combined, df_missing_from_full], ignore_index=True, sort=False)
    df_dev_combined = df_dev_combined.drop_duplicates(subset=["dev_id"])

n_dev = len(df_dev_combined)
out_path = os.path.join(OUT_DIR, "developer_info.csv")
df_dev_combined.to_csv(out_path, index=False)
log_summary("developer_info",
            len(df_vccfc_dev), len(df_norm_dev_new),
            len(df_vccfc_dev) + len(df_norm_dev_new),
            n_dev,
            note=f"{len(all_devids & set(df_dev_combined['dev_id'].dropna()))}/{len(all_devids)} dev_ids resolved")
print(f"  -> saved to {out_path}")


# ===========================================================================
# Summary table
# ===========================================================================
print("\n" + "=" * 80)
print("SUMMARY TABLE")
print("=" * 80)
print(f"{'Table':<22} {'VCC/FC':>10} {'Normal_v2':>12} {'Pre-dedup':>12} {'Post-dedup':>12}  Note")
print("-" * 100)
for row in summary_rows:
    print(f"{row['table']:<22} {row['vccfc_rows']:>10,} {row['normal_v2_rows']:>12,} "
          f"{row['combined_before_dedup']:>12,} {row['combined_after_dedup']:>12,}  {row['note']}")
print("=" * 80)

print("\nDone. Output folder:", OUT_DIR)
