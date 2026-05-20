"""
validate_norm_100.py
Validates all 8 normalized feature files against their source files using 100 random samples each.
"""
# Force UTF-8 output on Windows
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pickle
import numpy as np
import pandas as pd
import os

from pathlib import Path
BASE = str(Path(__file__).resolve().parents[2] / "data_new")
PROCESSED = os.path.join(BASE, "processed")
SCALER_PATH = os.path.join(PROCESSED, "scalers.pkl")

RNG_SEED = 42
N_SAMPLES = 100
TOLERANCE = 1e-5

# ---------------------------------------------------------------------------
# Load scalers
# ---------------------------------------------------------------------------
print("Loading scalers from:", SCALER_PATH)
with open(SCALER_PATH, "rb") as f:
    scalers = pickle.load(f)

print("Scaler keys:", list(scalers.keys()))
for k, v in scalers.items():
    if isinstance(v, dict):
        print(f"  {k}: cols={v.get('cols')}, transform={v.get('transform')}")
    else:
        print(f"  {k}: {type(v)}")
print()


def apply_scaler(raw_values, scaler_dict):
    """Apply log1p + RobustScaler transform to a 2D numpy array."""
    transform = scaler_dict.get("transform", "log1p+robust")
    scaler = scaler_dict["scaler"]
    if "log1p" in transform:
        vals = np.log1p(np.abs(raw_values.astype(float)))
    else:
        vals = raw_values.astype(float)
    return scaler.transform(vals)


def validate_file(label, src_path, norm_path, scaler_key, scaled_cols,
                  skip_cols=None, special_cols=None, fill_nulls=None,
                  extra_info=None):
    """
    Validate normalized file against source.

    Parameters
    ----------
    label         : display name
    src_path      : path to source CSV
    norm_path     : path to normalized CSV
    scaler_key    : key into scalers dict (or dict of col->key for per-col)
    scaled_cols   : list of columns that were scaled
    skip_cols     : columns present in source but NOT scaled and NOT verified
    special_cols  : dict of col -> preprocessing fn (applied before scaler)
    fill_nulls    : dict of col -> fill_value (applied before scaling)
    extra_info    : optional string for extra notes
    """
    print("=" * 70)
    print(f"VALIDATING: {label}")
    print(f"  Source : {src_path}")
    print(f"  Normed : {norm_path}")
    if extra_info:
        print(f"  Note   : {extra_info}")
    print()

    if not os.path.exists(src_path):
        print(f"  ERROR: source file not found: {src_path}")
        print()
        return

    if not os.path.exists(norm_path):
        print(f"  ERROR: normalized file not found: {norm_path}")
        print()
        return

    src_df = pd.read_csv(src_path, low_memory=False)
    norm_df = pd.read_csv(norm_path, low_memory=False)

    print(f"  Source shape : {src_df.shape}")
    print(f"  Normed shape : {norm_df.shape}")

    # Use common index length
    n_common = min(len(src_df), len(norm_df))
    src_df = src_df.iloc[:n_common].reset_index(drop=True)
    norm_df = norm_df.iloc[:n_common].reset_index(drop=True)

    rng = np.random.default_rng(RNG_SEED)
    sample_idx = rng.choice(n_common, size=min(N_SAMPLES, n_common), replace=False)

    src_sample = src_df.iloc[sample_idx].reset_index(drop=True)
    norm_sample = norm_df.iloc[sample_idx].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Validate scaled columns
    # ------------------------------------------------------------------
    total_checks = 0
    total_matches = 0
    mismatches = []

    if isinstance(scaler_key, dict):
        # per-column key mapping
        col_key_map = scaler_key
    else:
        col_key_map = {c: scaler_key for c in scaled_cols}

    for col in scaled_cols:
        if col not in src_sample.columns:
            print(f"  SKIP (not in source): {col}")
            continue
        if col not in norm_sample.columns:
            print(f"  SKIP (not in normed): {col}")
            continue

        key = col_key_map.get(col, scaler_key if isinstance(scaler_key, str) else None)
        if key is None or key not in scalers:
            print(f"  SKIP (no scaler key for): {col}")
            continue

        scaler_dict = scalers[key]
        scaler_cols = scaler_dict["cols"]

        if col not in scaler_cols:
            print(f"  SKIP (col not in scaler.cols for key={key}): {col}")
            continue

        col_idx_in_scaler = list(scaler_cols).index(col)

        raw_vals = src_sample[col].copy()

        # Apply fill_nulls if specified
        if fill_nulls and col in fill_nulls:
            raw_vals = raw_vals.fillna(fill_nulls[col])

        # Apply special preprocessing
        if special_cols and col in special_cols:
            raw_vals = special_cols[col](raw_vals)

        col_matches = 0
        col_total = 0
        for i in range(len(src_sample)):
            rv = raw_vals.iloc[i]
            stored = norm_sample[col].iloc[i]

            # Skip if raw is NaN and stored is NaN
            if pd.isna(rv) and pd.isna(stored):
                col_matches += 1
                col_total += 1
                continue
            if pd.isna(rv) or pd.isna(stored):
                mismatches.append({
                    "col": col, "idx": i,
                    "raw": rv, "stored": stored, "recomputed": "NaN mismatch"
                })
                col_total += 1
                continue

            # Recompute: log1p + scale
            transform = scaler_dict.get("transform", "log1p+robust")
            if "log1p" in transform:
                lv = np.log1p(abs(float(rv)))
            else:
                lv = float(rv)

            sc = scaler_dict["scaler"]
            # Build a 1-row array for all scaler cols, fill with median/0 elsewhere
            # then extract the right column
            n_cols = len(scaler_cols)
            row = np.zeros((1, n_cols))
            # fill each col with its center so transform is neutral for other cols
            for j in range(n_cols):
                row[0, j] = sc.center_[j] if hasattr(sc, 'center_') else 0.0
            # set our column
            if "log1p" in transform:
                row[0, col_idx_in_scaler] = np.log1p(abs(float(rv)))
            else:
                row[0, col_idx_in_scaler] = float(rv)

            recomputed_row = sc.transform(row)
            recomputed = recomputed_row[0, col_idx_in_scaler]

            if abs(recomputed - float(stored)) <= TOLERANCE:
                col_matches += 1
            else:
                mismatches.append({
                    "col": col, "idx": i,
                    "raw": rv, "stored": stored, "recomputed": recomputed
                })
            col_total += 1

        total_checks += col_total
        total_matches += col_matches
        status = "OK" if col_matches == col_total else f"FAIL ({col_total - col_matches} mismatches)"
        print(f"  {col:45s}: {col_matches}/{col_total} [{status}]")

    print()
    print(f"  TOTAL: {total_matches}/{total_checks} checks passed")
    if mismatches:
        print(f"  MISMATCHES (first 5):")
        for m in mismatches[:5]:
            print(f"    col={m['col']} row={m['idx']}: raw={m['raw']}, "
                  f"stored={m['stored']}, recomputed={m['recomputed']}")
    else:
        print("  All checks passed!")
    print()
    return total_matches, total_checks, mismatches


results = {}

# ---------------------------------------------------------------------------
# 1. function_info
# ---------------------------------------------------------------------------
results["function"] = validate_file(
    label="function_info_v4_merged.csv -> function_features_normalized.csv",
    src_path=os.path.join(BASE, "function_info_v4_merged.csv"),
    norm_path=os.path.join(PROCESSED, "function_features_normalized.csv"),
    scaler_key="function",
    scaled_cols=["num_lines_of_code", "complexity", "token_count", "length", "top_nesting_level"],
    skip_cols=["start_line", "end_line"],
)

# ---------------------------------------------------------------------------
# 2. file_info
# ---------------------------------------------------------------------------
results["file"] = validate_file(
    label="file_info_clean.csv -> file_features_normalized.csv",
    src_path=os.path.join(BASE, "file_info_clean.csv"),
    norm_path=os.path.join(PROCESSED, "file_features_normalized.csv"),
    scaler_key="file",
    scaled_cols=["num_lines_added", "num_lines_deleted", "num_method_changed",
                 "num_lines_of_code", "complexity", "token_count"],
)

# ---------------------------------------------------------------------------
# 3. commit_info
# ---------------------------------------------------------------------------
timezone_preproc = lambda s: s.astype(float) / 3600.0

results["commit"] = validate_file(
    label="commit_info.csv -> commit_info_normalized.csv",
    src_path=os.path.join(BASE, "commit_info.csv"),
    norm_path=os.path.join(PROCESSED, "commit_info_normalized.csv"),
    scaler_key={
        "num_lines_deleted":   "commit_counts",
        "num_lines_added":     "commit_counts",
        "num_lines_changed":   "commit_counts",
        "num_files_changed":   "commit_counts",
        "author_timezone":     "commit_timezone",
        "committer_timezone":  "commit_timezone",
    },
    scaled_cols=["num_lines_deleted", "num_lines_added", "num_lines_changed",
                 "num_files_changed", "author_timezone", "committer_timezone"],
    special_cols={
        "author_timezone":    timezone_preproc,
        "committer_timezone": timezone_preproc,
    },
    extra_info="author_timezone/committer_timezone divided by 3600 before scaling",
)

# ---------------------------------------------------------------------------
# 4. commit_level_features
# ---------------------------------------------------------------------------
results["commit_level"] = validate_file(
    label="final_commit_level_features.csv -> commit_level_features_normalized.csv",
    src_path=os.path.join(BASE, "final_commit_level_features.csv"),
    norm_path=os.path.join(PROCESSED, "commit_level_features_normalized.csv"),
    scaler_key="commit_level",
    scaled_cols=["pr_count_30d", "pr_count_90d", "pr_count_180d", "pr_age_median",
                 "issue_open_30d", "issue_open_90d", "issue_open_180d", "issue_age_median",
                 "tags_last_180d", "activity_since_last_tag"],
)

# ---------------------------------------------------------------------------
# 5. hunk_info
# ---------------------------------------------------------------------------
results["hunk"] = validate_file(
    label="hunk_info_v4_merged.csv -> hunk_features_normalized.csv",
    src_path=os.path.join(BASE, "hunk_info_v4_merged.csv"),
    norm_path=os.path.join(PROCESSED, "hunk_features_normalized.csv"),
    scaler_key="hunk",
    scaled_cols=["num_lines_of_code", "complexity", "token_count", "length"],
)

# ---------------------------------------------------------------------------
# 6. developer_info
# ---------------------------------------------------------------------------
results["developer"] = validate_file(
    label="developer_info_clean.csv -> developer_features_normalized.csv",
    src_path=os.path.join(BASE, "developer_info_clean.csv"),
    norm_path=os.path.join(PROCESSED, "developer_features_normalized.csv"),
    scaler_key="developer",
    scaled_cols=["total_commits", "active_weeks", "commits_as_committer",
                 "total_issues", "total_pull_requests"],
    fill_nulls={"commits_as_committer": 0},
    extra_info="commits_as_committer NaN filled with 0 before scaling",
)

# ---------------------------------------------------------------------------
# 7. ownership_window
# ---------------------------------------------------------------------------
results["ownership"] = validate_file(
    label="ownership_window.csv -> ownership_features_normalized.csv",
    src_path=os.path.join(BASE, "ownership_window.csv"),
    norm_path=os.path.join(PROCESSED, "ownership_features_normalized.csv"),
    scaler_key="ownership",
    scaled_cols=["lines_owned", "edits_in_window", "lines_added_in_window",
                 "lines_deleted_in_window", "total_lines", "total_devs"],
)

# ---------------------------------------------------------------------------
# 8. repository_info
# ---------------------------------------------------------------------------
results["repository"] = validate_file(
    label="repository_info.csv -> repository_features_normalized.csv",
    src_path=os.path.join(BASE, "repository_info.csv"),
    norm_path=os.path.join(PROCESSED, "repository_features_normalized.csv"),
    scaler_key="repository",
    scaled_cols=["forks_count", "stars_count", "size", "open_issues_count",
                 "total_commits", "releases_count", "tags_count"],
    extra_info="contributors_count skipped (3 non-numeric -> NaN -> median fill, excluded from validation)",
)

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("=" * 70)
print("SUMMARY")
print("=" * 70)
for name, res in results.items():
    if res is None:
        print(f"  {name:20s}: ERROR (file not found or exception)")
    else:
        m, t, mismatches = res
        status = "PASS" if m == t else f"FAIL ({t - m} mismatches)"
        print(f"  {name:20s}: {m}/{t} [{status}]")
