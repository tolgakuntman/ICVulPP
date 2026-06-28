"""
prepare_sharing_tables.py

Produces two clean tables for sharing with supervisor:

1. function_info_merged.csv
   - v4 as primary (74k rows)
   - v2 rows appended for commits absent from v4 (gap fill)
   - v2 rows get function_change_type=NaN, extraction_method='v2_fallback'
   - Deduplication: keep v4 if same (hash, name, filename, before_change) in both

2. file_info_clean.csv
   - v4 file_info without raw source code columns:
     diff, diff_parsed, code_after, code_before
   - Keeps all metric columns
"""

import pandas as pd
from pathlib import Path

ROOT    = Path(__file__).parent.parent
DATA    = ROOT / "DATA_FINAL"
V4_DIR  = DATA / "v4"
V2_DIR  = DATA / "normals" / "processed_v2"
OUT_DIR = DATA / "sharing"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 1. function_info merge ─────────────────────────────────────────────────

print("Loading v4 function_info...")
v4 = pd.read_csv(V4_DIR / "function_info_v4_merged.csv", low_memory=False)
print(f"  v4 rows: {len(v4):,}  |  unique hashes: {v4['hash'].nunique():,}")

v4_hashes = set(v4["hash"])

print("Loading v2 function_info...")
v2 = pd.read_csv(V2_DIR / "function_info_v2_merged.csv", low_memory=False)
print(f"  v2 rows: {len(v2):,}  |  unique hashes: {v2['hash'].nunique():,}")

# Keep only v2 rows whose commit hash is absent from v4
v2_gap = v2[~v2["hash"].isin(v4_hashes)].copy()
print(f"  v2 gap-fill rows (commits absent from v4): {len(v2_gap):,}  "
      f"| unique hashes: {v2_gap['hash'].nunique():,}")

# Add columns that v4 has but v2 doesn't
v2_gap["function_change_type"] = pd.NA
v2_gap["extraction_method"] = "v2_fallback"

# Align column order to v4
v2_gap = v2_gap[v4.columns]

merged = pd.concat([v4, v2_gap], ignore_index=True)

# Safety dedup: if same (hash, name, filename, before_change) appears in both,
# v4 rows come first so keep='first' retains v4.
dedup_keys = ["hash", "name", "filename", "before_change"]
before = len(merged)
merged = merged.drop_duplicates(subset=dedup_keys, keep="first")
print(f"  Dedup removed {before - len(merged):,} rows")

out_fn = OUT_DIR / "function_info_merged.csv"
merged.to_csv(out_fn, index=False)
print(f"\n✓ Saved: {out_fn}")
print(f"  Total rows: {len(merged):,}  |  unique hashes: {merged['hash'].nunique():,}")


# ── 2. file_info stripped ──────────────────────────────────────────────────

RAW_CODE_COLS = {"diff", "diff_parsed", "code_after", "code_before"}

print("\nLoading v4 file_info (metrics only)...")
all_file_cols = pd.read_csv(
    V4_DIR / "file_info_v4_merged.csv", nrows=0
).columns.tolist()

keep_cols = [c for c in all_file_cols if c not in RAW_CODE_COLS]
print(f"  Keeping {len(keep_cols)} of {len(all_file_cols)} columns "
      f"(dropped: {sorted(RAW_CODE_COLS)})")

files = pd.read_csv(
    V4_DIR / "file_info_v4_merged.csv",
    usecols=keep_cols,
    low_memory=False,
)
print(f"  Rows: {len(files):,}")

out_fi = OUT_DIR / "file_info_clean.csv"
files.to_csv(out_fi, index=False)
print(f"\n✓ Saved: {out_fi}")
print(f"  File size: {out_fi.stat().st_size / 1e6:.1f} MB")

print("\nDone. Files written to:", OUT_DIR)
