"""
normalize_gnn_node_features.py
-------------------------------
Normalizes numeric code metrics in the GNN node feature tables produced by
`create_gnn_node_tables.py`.

Pipeline per file:
  1. Drop zero-variance numeric columns
  2. Fill NaN -> 0 (ADD functions have no before-state; some file metrics missing)
  3. log1p on all numeric columns (non-negative counts/sizes, heavily skewed)
  4. StandardScaler -> mean~0, std~1
  5. Identity/string columns passed through unchanged (hash, name, filename,
     function_change_type, before_change)

Inputs (graph_ready_sampling_v2/features/):
  function_info_gnn.csv
  file_info_gnn.csv
  hunk_info_gnn.csv

Outputs (same directory, '_normalized' suffix):
  function_info_gnn_normalized.csv
  file_info_gnn_normalized.csv
  hunk_info_gnn_normalized.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

ROOT     = Path(__file__).resolve().parents[1]
V2_OUT   = ROOT / "DATA_FINAL"                       # artifacts under DATA_FINAL
FEAT_DIR = V2_OUT / "features"

# Identifier / categorical columns — pass through unchanged, never normalize
ID_COLS = {"hash", "name", "filename", "function_change_type", "before_change"}


def normalize(df: pd.DataFrame, label: str) -> pd.DataFrame:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  Input:  {df.shape[0]:,} rows x {df.shape[1]} cols")

    # Step 1: drop zero-variance numeric columns
    num_cols = [c for c in df.select_dtypes(include="number").columns if c not in ID_COLS]
    zero_var = [c for c in num_cols if df[c].nunique() <= 1]
    if zero_var:
        print(f"  Drop zero-variance: {zero_var}")
        df = df.drop(columns=zero_var)
        num_cols = [c for c in num_cols if c not in zero_var]

    # Step 2: fill NaN -> 0
    null_counts = df[num_cols].isna().sum()
    if null_counts.sum() > 0:
        print(f"  Fill NaN->0 in: {null_counts[null_counts>0].to_dict()}")
        df[num_cols] = df[num_cols].fillna(0)

    # Step 3: log1p (clip negatives to 0 first — some delta-style cols may be signed)
    df[num_cols] = np.log1p(df[num_cols].clip(lower=0))

    # Step 4: StandardScaler
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    # Verify
    means = df[num_cols].mean()
    stds  = df[num_cols].std()
    bad_mean = means[means.abs() > 0.01]
    bad_std  = stds[(stds - 1).abs() > 0.05]
    if bad_mean.empty and bad_std.empty:
        print(f"  PASS  mean~0 std~1 on all {len(num_cols)} numeric cols")
    else:
        if not bad_mean.empty:
            print(f"  WARN  mean off: {bad_mean.to_dict()}")
        if not bad_std.empty:
            print(f"  WARN  std off:  {bad_std.to_dict()}")

    nans = df[num_cols].isna().sum().sum()
    infs = np.isinf(df[num_cols].values).sum()
    print(f"  NaN={nans}  Inf={infs}")
    print(f"  Output: {df.shape[0]:,} rows x {df.shape[1]} cols")
    print(f"  Numeric cols: {num_cols}")
    return df


# ── function_info ─────────────────────────────────────────────────────────────
fn = pd.read_csv(FEAT_DIR / "function_info_gnn.csv", low_memory=False)
fn_norm = normalize(fn, "function_info_gnn")
out = FEAT_DIR / "function_info_gnn_normalized.csv"
fn_norm.to_csv(out, index=False)
print(f"  Saved -> {out}")

# ── file_info ─────────────────────────────────────────────────────────────────
fi = pd.read_csv(FEAT_DIR / "file_info_gnn.csv", low_memory=False)
fi_norm = normalize(fi, "file_info_gnn")
out = FEAT_DIR / "file_info_gnn_normalized.csv"
fi_norm.to_csv(out, index=False)
print(f"  Saved -> {out}")

# ── hunk_info ─────────────────────────────────────────────────────────────────
hi = pd.read_csv(FEAT_DIR / "hunk_info_gnn.csv", low_memory=False)
hi_norm = normalize(hi, "hunk_info_gnn")
out = FEAT_DIR / "hunk_info_gnn_normalized.csv"
hi_norm.to_csv(out, index=False)
print(f"  Saved -> {out}")
