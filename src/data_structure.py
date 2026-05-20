"""
ICVul++ canonical column schemas.

This module defines column lists for two distinct layers of the pipeline.
Keep them separate — they are not interchangeable.

================================================================================
Layer 1 — EXTRACTION-TIME schemas (used by src/ extraction code)
================================================================================
These define the columns written by the raw extraction scripts:
  - repo_extraction.py / main.py        -> repo_info schema  (repo_columns)
  - main.py step 2                       -> cve_fc_vcc_mapping (cve_cwe_commit_columns)
  - vcc_extraction.py                    -> commit_info (commit_columns) + raw
                                            file_info / function_info shells
  - function_extraction_v2.py / _v4.py   -> file_info / function_info chunks
  - merge_extraction_v2.py               -> v2-merged file/function/hunk tables

DO NOT rename or reorder fields in these without also updating the listed
extraction scripts that import them — they pass the lists directly to
pandas.DataFrame(columns=...).

================================================================================
Layer 2 — GRAPH-READY schemas (data_new/graph_ready_sampling_v2/*.csv)
================================================================================
These describe the assembled tables shipped to the downstream graph builder
(thesis/src/graph_builder.py). They are produced by:
  - scripts/merge_to_graph_ready_v2.py   -> commit_info, function_info,
                                            file_info, hunk_info, ownership
  - scripts/compute_dev_tables_v2.py     -> developer_info, commit_author

These lists are reference-only (not imported by extraction code). They differ
from the extraction-time schemas because the assembler:
  - drops large code columns from file_info (diff, diff_parsed, code_after,
    code_before),
  - adds post-merge columns to commit_info (commit_label, cwe_id, repo_url),
  - merges v4 VCC/FC rows with v2 normal-shard rows (adding code_before,
    loc_before, complexity_before, tokens_before to function_info — populated
    for normals only; see DATASET.md),
  - replaces the original per-developer-static developer_info with a
    per-commit time-bounded experience table (16 cols).

commit_label values in the shipped tables: {'VCC', 'FC', 'normal'}.
"""

# ============================================================================
# Layer 1 — Extraction-time schemas
# ============================================================================

# Table 0 — Repository info (repo_extraction.py / main.py step 1)
repo_columns = [
    'repo_url',
    'repo_name',
    'owner',
    'description',
    'date_created',
    'date_last_push',
    'homepage',
    'repo_language',
    'forks_count',
    'stars_count',
    'size',
    'topics',
    'open_issues_count',
    'total_commits',
    'contributors_count',
    'releases_count',
    'tags_count',
    'collecting_date',
]

# Table 1 — CVE → FC → VCC mapping (main.py step 2 → cve_fc_vcc_mapping.csv)
# vcc_hash is a serialized Python list-string; parse with ast.literal_eval().
cve_cwe_commit_columns = [
    'cve_id',
    'cwe_id',
    'repo_url',
    'fc_hash',
    'vcc_hash',
]

# Table 2 — Commit info as written by vcc_extraction.py (VCC/FC only at this stage).
# Note: the field is 'commit_type' here (extraction-time), with values 'VCC' or 'FC'.
# The graph-ready assembler renames/extends this to 'commit_label' and adds
# 'normal' as a third value.
commit_columns = [
    'hash',
    'commit_type',
    'msg',
    'author',
    'author_date',
    'author_timezone',
    'committer',
    'committer_date',
    'committer_timezone',
    'in_main_branch',
    'merge',
    'parents',
    'num_lines_deleted',
    'num_lines_added',
    'num_lines_changed',
    'num_files_changed',
    'dmm_unit_size',
    'dmm_unit_complexity',
    'dmm_unit_interfacing',
]

# Table 3 — File info written by function_extraction_v2.py / _v4.py.
# Carries full source code in code_before / code_after — these are STRIPPED by
# the graph-ready assembler. See graph_ready_file_columns for the shipped view.
file_columns = [
    'hash',
    'commit_label',         # 'VCC' or 'FC' at extraction time
    'filename',
    'old_path',
    'new_path',
    'change_type',
    'diff',
    'diff_parsed',
    'num_lines_added',
    'num_lines_deleted',
    'code_after',
    'code_before',
    'num_method_changed',
    'num_lines_of_code',
    'complexity',
    'token_count',
]

# Table 4 — Function info written by function_extraction_v2.py / _v4.py.
# v4 emits these columns plus 'extraction_method' (FUNC_EXTRA_COLS) and hunks
# add 'node_type' (HUNK_EXTRA_COLS).
# Pre/post code is encoded across two rows via before_change (True = pre,
# False = post); the column 'code' holds whichever side the row represents.
function_columns = [
    'hash',
    'commit_label',         # 'VCC' or 'FC' at extraction time
    'name',
    'filename',
    'num_lines_of_code',
    'complexity',
    'token_count',
    'parameters',
    'signature',
    'start_line',
    'end_line',
    'length',
    'top_nesting_level',
    'code',
    'before_change',        # 'True' (pre-commit body) | 'False' (post-commit body)
    'function_change_type', # ADD | MODIFY | DELETE | RENAME | REFACTOR
]


# ============================================================================
# Layer 2 — Graph-ready schemas (data_new/graph_ready_sampling_v2/*.csv)
# Reference only; not imported by extraction code.
# ============================================================================

# commit_info.csv — 21 cols
graph_ready_commit_columns = [
    'hash',
    'msg',
    'author',
    'author_date',
    'author_timezone',
    'committer',
    'committer_date',
    'committer_timezone',
    'in_main_branch',
    'merge',
    'parents',
    'num_lines_deleted',
    'num_lines_added',
    'num_lines_changed',
    'num_files_changed',
    'dmm_unit_size',
    'dmm_unit_complexity',
    'dmm_unit_interfacing',
    'commit_label',         # 'VCC' | 'FC' | 'normal'
    'cwe_id',               # null for normal
    'repo_url',
]

# file_info.csv — 12 cols (code columns dropped from extraction-time schema)
graph_ready_file_columns = [
    'hash',
    'commit_label',
    'filename',
    'old_path',
    'new_path',
    'change_type',
    'num_lines_added',
    'num_lines_deleted',
    'num_method_changed',
    'num_lines_of_code',
    'complexity',
    'token_count',
]

# function_info.csv — 21 cols
# VCC/FC rows populate code (+ before_change pairs); code_before/loc_before/
# complexity_before/tokens_before are populated only for normals (Option A
# single-row representation).
graph_ready_function_columns = [
    'hash',
    'commit_label',
    'name',
    'filename',
    'num_lines_of_code',
    'complexity',
    'token_count',
    'parameters',
    'signature',
    'start_line',
    'end_line',
    'length',
    'top_nesting_level',
    'code',
    'before_change',
    'function_change_type',
    'extraction_method',    # v4 metadata
    'code_before',          # normal-pipeline only; empty for VCC/FC
    'loc_before',           # normal-pipeline only
    'complexity_before',    # normal-pipeline only
    'tokens_before',        # normal-pipeline only
]

# hunk_info.csv — 18 cols (function-shaped + node_type, no Option A columns)
graph_ready_hunk_columns = [
    'hash',
    'commit_label',
    'name',
    'filename',
    'num_lines_of_code',
    'complexity',
    'token_count',
    'parameters',
    'signature',
    'start_line',
    'end_line',
    'length',
    'top_nesting_level',
    'code',
    'before_change',
    'function_change_type',
    'extraction_method',
    'node_type',            # 'hunk'
]

# ownership.csv — 16 cols
# Per (commit, file, dev, window) ownership window. window_days ∈ {30, 90, 180}.
graph_ready_ownership_columns = [
    'file_id',                  # surrogate file id
    'commit_hash',              # anchor commit (FK -> commit_info.hash)
    'commit_label',
    'file_path',                # resolved file path at anchor
    'window_days',              # 30 | 90 | 180
    'window_start',             # anchor_date - window_days (ISO)
    'window_end',               # anchor_date (ISO)
    'dev_id',                   # SHA256 of normalized email
    'dev_email',
    'ownership_ratio',          # blame ownership at anchor (0-1)
    'lines_owned',              # lines owned at anchor
    'edits_in_window',          # commits by dev in window
    'lines_added_in_window',
    'lines_deleted_in_window',
    'total_lines',              # total lines in file at anchor
    'total_devs',               # total devs touching file in window
]

# developer_info.csv — 16 cols
# Per-commit time-bounded developer experience (NOT a static per-dev table).
# All features use a strict < author_date cutoff to avoid future leakage.
# See dataset_changelog.md (2026-04-09) for the feature audit.
graph_ready_developer_info_columns = [
    'commit_hash',
    'dev_email',
    'role',                                # 'author' | 'committer'
    'repo_url',
    'author_date',
    'repo_total_commits_before',
    'repo_active_weeks_before',
    'repo_tenure_days',
    'repo_commits_as_committer_before',
    'recent_commits_30d',
    'recent_commits_90d',                  # redundant with 30d; drop for GNN
    'recent_commits_180d',                 # redundant with 30d; drop for GNN
    'time_since_last_commit_days',
    'experience_percentile_in_repo',
    'cross_repo_commits_before',
    'num_repos_contributed_before',
]

# commit_author.csv — 3 cols (lightweight edge lookup)
graph_ready_commit_author_columns = [
    'commit_hash',
    'role',                # 'author' | 'committer'
    'dev_id',              # FK -> developer_info.dev_email (joined via dev_email)
]


# ----------------------------------------------------------------------------
# Notes on retired schemas
# ----------------------------------------------------------------------------
# The following tables were used by earlier SDLC extraction (issues_extraction_v2.py,
# pr_extraction_v3.py, release_tags_extraction_v2.py and the *_cve_pairs_v* filters,
# plus the static developer_info aggregates) but are no longer shipped as separate
# tables. SDLC signal is now folded into engineered features in
# `data/graph_data/final_commit_level_features_full.csv` (per-commit features:
# pr_count, issue_open_at_anchor, pr_to_issue_open_ratio_90d, issue_close_rate_180d,
# pr_merge_or_close_rate_180d, activity_since_last_tag, has_release_pressure_180d,
# release-tag window features, etc.). See `scripts/compute_sdlc_full_normal.py`
# and `src/compute_sdlc_features.py`.
#
# Retired (no surviving importer):
#   issue_columns, pull_request_columns, release_tag_columns, github_label_columns,
#   the old static developer_info_columns, the old ownership_window_columns
#   (12-col variant).
