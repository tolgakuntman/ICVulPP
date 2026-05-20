"""
survey_numeric.py — Surveys numerical/tabular features in ICVul++ dataset files.
For each file: lists column names, dtypes, and basic stats for numeric columns.
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path

BASE = str(Path(__file__).resolve().parents[2] / "data_new")

FILES = [
    {
        "label": "1. function_info_v4_merged.csv",
        "path": os.path.join(BASE, "function_info_v4_merged.csv"),
        "skip_cols": {
            "code", "signature", "name", "filename", "parameters",
            "extraction_method", "hash", "commit_label", "before_change",
            "function_change_type"
        },
    },
    {
        "label": "2. file_info_clean.csv",
        "path": os.path.join(BASE, "file_info_clean.csv"),
        "skip_cols": {"filename", "hash"},
    },
    {
        "label": "3. commit_info.csv",
        "path": os.path.join(BASE, "commit_info.csv"),
        "skip_cols": {"hash", "commit_type", "msg"},
    },
    {
        "label": "4. commit_author_clean.csv",
        "path": os.path.join(BASE, "commit_author_clean.csv"),
        "skip_cols": {
            "hash", "author_email", "author_name",
            "author_name_clean", "dominant_language"
        },
    },
    {
        "label": "5. final_commit_level_features.csv",
        "path": os.path.join(BASE, "final_commit_level_features.csv"),
        "skip_cols": {"hash", "commit_type"},
    },
]


def survey_file(label, path, skip_cols):
    print("=" * 72)
    print(f"FILE: {label}")
    print("=" * 72)

    # Peek at header to determine usecols
    header = pd.read_csv(path, nrows=0)
    all_cols = list(header.columns)
    use_cols = [c for c in all_cols if c not in skip_cols]

    print(f"Total columns in file : {len(all_cols)}")
    print(f"Skipped columns       : {sorted(skip_cols & set(all_cols))}")
    print(f"Loaded columns        : {len(use_cols)}")
    print()

    df = pd.read_csv(path, usecols=use_cols, low_memory=False)

    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} cols")
    print()

    # All column dtypes
    print("--- All column dtypes ---")
    for col in df.columns:
        print(f"  {col:<55} {str(df[col].dtype)}")
    print()

    # Numeric columns only
    num_df = df.select_dtypes(include=[np.number])
    if num_df.empty:
        print("  (no numeric columns found)")
        print()
        return

    print(f"--- Numeric column stats ({len(num_df.columns)} columns) ---")
    header_fmt = (
        f"{'Column':<50} {'dtype':<10} {'min':>14} {'max':>14} "
        f"{'mean':>14} {'std':>14} {'nulls':>8}"
    )
    print(header_fmt)
    print("-" * len(header_fmt))

    for col in num_df.columns:
        s = num_df[col]
        nulls = int(s.isna().sum())
        col_min  = f"{s.min():.4g}"  if s.notna().any() else "NaN"
        col_max  = f"{s.max():.4g}"  if s.notna().any() else "NaN"
        col_mean = f"{s.mean():.4g}" if s.notna().any() else "NaN"
        col_std  = f"{s.std():.4g}"  if s.notna().any() else "NaN"
        print(
            f"  {col:<48} {str(s.dtype):<10} "
            f"{col_min:>14} {col_max:>14} {col_mean:>14} {col_std:>14} {nulls:>8}"
        )
    print()


for spec in FILES:
    survey_file(spec["label"], spec["path"], spec["skip_cols"])

print("=" * 72)
print("Survey complete.")
