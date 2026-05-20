# Dataset

Reference document for the ICVul++ extended dataset used by the GNN-based
just-in-time vulnerability prediction thesis. Describes what we ship, where
it lives, and how to read it. For a project-level overview see
[`README.md`](README.md).

Column-level schemas live in `src/data_structure.py`. This file gives the
high-level layout, conventions, provenance, and recommended usage.

---

## Table of Contents

1. [Core Concepts](#core-concepts)
2. [File Locations](#file-locations)
3. [Schema Reference](#schema-reference)
4. [Two Pre/Post-Code Conventions](#two-prepost-code-conventions)
5. [What Is a Hunk?](#what-is-a-hunk)
6. [Version History (v2 → v3 → v4)](#version-history)
7. [Coverage Statistics](#coverage-statistics)
8. [Recommended Usage for Graph Construction](#recommended-usage-for-graph-construction)
9. [Ground Truth Mapping](#ground-truth-mapping)

---

## Core Concepts

| Term | Meaning |
|------|---------|
| **FC** (Fix Commit) | The git commit that patched a vulnerability. `commit_label = 'FC'`. Used as a negative class in training. |
| **VCC** (Vulnerability Contributing Commit) | The git commit that *introduced* the vulnerability. `commit_label = 'VCC'`. Positive class. |
| **normal** | A non-vulnerability-related commit sampled from the same repos to serve as a realistic negative population. `commit_label = 'normal'`. Negative class. |
| **CVE** | A publicly disclosed vulnerability. Each CVE has one FC and one or more VCCs (SZZ-style blame can produce a list). |
| **before_change** | `'True'` row = function body *before* the commit (pre-state). `'False'` row = function body *after* the commit (post-state). Used by **VCC/FC** rows to encode pre/post via row pairs. |
| **function_change_type** | What happened to the function in the commit: `MODIFY`, `ADD`, `DELETE`, `RENAME`, `REFACTOR`. |
| **extraction_method** | How v4 found the function: `fc_anchored` (resolved via FC-modified filename), `cross_file` (matched across renames), `fallback` (extracted from VCC diff directly). **Pipeline metadata — not a GNN feature.** |
| **has_sdlc_data** | Flag in `final_commit_level_features_full.csv` distinguishing legitimate zeros (active GitHub repo, no SDLC activity) from missing data (email-only repos, pre-GitHub commits). |
| **commit_label vs commit_type** | At extraction time (raw `src/` outputs) the field is `commit_type` with values `{VCC, FC}`. The graph-ready assembler renames it to `commit_label` and adds `normal` as a third value. The shipped tables use `commit_label`. |

---

## File Locations

All paths relative to project root.

### Final GNN dataset — **use this for graph construction**

`data_new/graph_ready_sampling_v2/` is the single source of truth for the
downstream graph builder (`thesis/src/graph_builder.py`). Produced by
`scripts/merge_to_graph_ready_v2.py` + `scripts/compute_dev_tables_v2.py`.

| File | Rows | Size | Purpose |
|------|------|------|---------|
| `commit_info.csv` | 34,397 | 16 MB | Commit-level metadata. 5,911 VCC + 2,862 FC + 25,624 normal. |
| `function_info.csv` | 334,425 | 1.2 GB | Function nodes. Carries `code` (pre/post via two-row convention for VCC/FC; post-only single-row for normal with `code_before` populated). |
| `file_info.csv` | 200,291 | 29 MB | File context. Code columns stripped. |
| `hunk_info.csv` | 94,764 | 59 MB | Sub-function fallback nodes (Lizard couldn't parse). |
| `ownership.csv` | 3,215,378 | 858 MB | Per (commit, file, dev, window) ownership records. `window_days ∈ {30, 90, 180}`. |
| `commit_author.csv` | 44,249 | 3 MB | Lightweight commit → developer edge. |
| `developer_info.csv` | 44,249 | 8 MB | Per-commit time-bounded developer experience (16 cols). All features use strict `< author_date` cutoff. |

### Engineered commit-level features (joined to commits)

| File | Rows | Purpose |
|------|------|---------|
| `data/graph_data/final_commit_level_features_full.csv` | 40,286 | SDLC features per commit: `pr_count`, `issue_open_at_anchor`, `pr_to_issue_open_ratio_90d`, `issue_close_rate_180d`, `pr_merge_or_close_rate_180d`, `activity_since_last_tag`, `has_release_pressure_180d`, release-tag window features (`days_to_next_tag`, `prev_tag_dt`, etc.), plus `has_sdlc_data` flag. Label column: `y_binary`. |

### VCC/FC-only sub-deliverable (reference / baselines)

The raw v4 extraction is preserved for reproducibility and for projects that
only need the VCC/FC slice.

| File | Rows | Size | Purpose |
|------|------|------|---------|
| `data_new/processed_v4_fixed/function_info_v4_merged.csv` | 74,095 | 158 MB | v4 functions (VCC/FC only). |
| `data_new/processed_v4_fixed/file_info_v4_merged.csv` | 25,806 | 1.9 GB | v4 file info **with** `diff`, `diff_parsed`, `code_before`, `code_after`. Always use `usecols=`. |
| `data_new/processed_v4_fixed/hunk_info_v4_merged.csv` | 7,697 | 9 MB | v4 hunk fallbacks. |

### Ground truth & metadata

| File | Purpose |
|------|---------|
| `data/processed/cve_fc_vcc_mapping.csv` | CVE → FC hash + list of VCC hashes. `vcc_hash` is a serialized Python list string — parse with `ast.literal_eval()`. |
| `data_new/processed/final_cves.csv` | CVE descriptions, CWE IDs, published/modified dates. |
| `data_new/processed/repository_info.csv` | Repo-level metadata (stars, forks, language, topics, etc.). |

### Sharing tables (code-stripped, intended for external sharing)

| File | Purpose |
|------|---------|
| `data_new/sharing/function_info_merged.csv` | Merged v2 + v4 function metadata, code columns removed. |
| `data_new/sharing/file_info_clean.csv` | File metadata, full source code removed. |

### Legacy / archived versions (do not use)

| Path | Status |
|------|--------|
| `data/processed/function_info.csv` (v2) | Superseded by v4 |
| `data_new/processed_v3/function_info_v3_merged.csv` | v3 had cross-file and namespace-matching bugs |
| `data_new/processed_v5/` | v5 was an experimental re-extraction; not in the final pipeline |
| `data_new/embedding_v5/` | Embeddings from the dead v5 lineage |
| `data_new/sampling_v3*/` | v3 unique-12D sampling experiment; v2 matched normals is the final choice |
| `data_new/graph_ready/` | Earlier consolidation; superseded by `graph_ready_sampling_v2/` |

---

## Schema Reference

Column-level definitions live in `src/data_structure.py`. Two tiers:

| Tier | Constants in `data_structure.py` | Where it applies |
|------|----------------------------------|------------------|
| **Extraction-time** | `repo_columns`, `cve_cwe_commit_columns`, `commit_columns`, `file_columns`, `function_columns` | Used by `src/vcc_extraction.py`, `src/function_extraction_v4.py`, `src/merge_extraction_v2.py`. Imported as `pd.DataFrame(columns=...)` arguments. |
| **Graph-ready** | `graph_ready_commit_columns`, `graph_ready_file_columns`, `graph_ready_function_columns`, `graph_ready_hunk_columns`, `graph_ready_ownership_columns`, `graph_ready_developer_info_columns`, `graph_ready_commit_author_columns` | The 7 tables shipped in `data_new/graph_ready_sampling_v2/`. Reference only — not imported by extraction code. |

The shipped graph-ready tables differ from extraction-time outputs because the
assembler:
- drops the heavy code columns from `file_info` (`diff`, `diff_parsed`,
  `code_after`, `code_before`);
- merges v4 VCC/FC rows with v2 normal-shard rows (adds `extraction_method`,
  `code_before`, `loc_before`, `complexity_before`, `tokens_before` to
  `function_info` — see next section);
- adds `commit_label`, `cwe_id`, `repo_url` to `commit_info` after merging
  with the CVE mapping;
- replaces the original per-developer-static `developer_info` with a
  per-commit time-bounded experience table.

---

## Two Pre/Post-Code Conventions

The shipped `function_info.csv` mixes two conventions because VCC/FC and
normal commits were extracted by different pipelines. **Consumers must
branch on `commit_label`** to recover pre-state correctly.

### VCC/FC → row-pair convention

For modified functions, extraction emits **two rows per (commit, function)**:

| Row | `before_change` | `code` holds |
|-----|-----------------|--------------|
| pre-row | `'True'`  | the function body **before** the commit |
| post-row | `'False'` | the function body **after** the commit |

The columns `code_before`, `loc_before`, `complexity_before`, `tokens_before`
are **empty** (`''`) for all VCC/FC rows.

Per-`function_change_type` row pattern:

| `function_change_type` | Pre-row (`True`) | Post-row (`False`) |
|------------------------|------------------|--------------------|
| `MODIFY`               | ✓                | ✓                  |
| `ADD`                  | ✗                | ✓                  |
| `DELETE`               | ✓                | ✗                  |
| `RENAME`               | ✓ (old name)     | ✓ (new name)       |
| `REFACTOR`             | ✓                | ✓ (treated as DEL+ADD) |

### normal → Option A single-row convention

Normal commits use a **single row per (commit, function)** with both states
on the same row:

| Column        | Holds |
|---------------|-------|
| `code`        | post-commit body |
| `code_before` | pre-commit body (`''` for `ADD`) |
| `loc_before` / `complexity_before` / `tokens_before` | corresponding metrics for the pre-snapshot |
| `before_change` | always `'False'` (no paired pre-row exists) |

### Consumer guidance

Graph builders that want a `(emb_before, emb_after)` per function must branch:

```python
if commit_label in ('VCC', 'FC'):
    # Find paired before_change='True' row (same hash + filename + name).
    # If absent (ADD), code_before := '' (zero embedding).
else:  # 'normal'
    # Use code_before column on the same row directly.
```

Applying a single rule uniformly will silently lose pre-state for one class.

---

## What Is a Hunk?

A **hunk** is a contiguous block of changed lines extracted from a git diff,
used as a fallback when the function parser (Lizard) cannot resolve a
complete function boundary.

**When hunks appear:**
- Header files (`.h`, `.hpp`) where bodies are declarations only
- Macro-heavy code where the parser fails
- Very short changes (1–3 lines) outside any parseable function

**In `hunk_info.csv`:** `node_type = 'hunk'`, `extraction_method = 'fallback'`,
`parameters` and `signature` are empty. All other numeric columns share the
function schema, so hunk nodes can be a distinct node type with the same
feature vector shape.

---

## Version History

| Version | Status | Function rows (VCC+FC) | Notes |
|---------|--------|------------------------|-------|
| v2 | Legacy (kept as gap-fill reference for some commits) | 38,248 | FC functions only, no `function_change_type` |
| v3 | Superseded | 41,023 | Cross-file and namespace-matching bugs |
| **v4 (current)** | **Production** | **74,095** | FC-anchored + cross-file + fallback; adds `function_change_type`, `extraction_method` |
| v5 | Experimental, **not shipped** | n/a | Re-extraction attempt; fed an alternate `graph_ready_v2_clean`/`v3_dedup` lineage that was abandoned |

v4 fixed three v3 issues:

1. **Cross-file moves** — function moved between VCC and FC across files; v3 gave up when filenames differed.
2. **ADD in cross-file search** — functions added at VCC time and later modified at FC time were missed by v3.
3. **Namespace prefix inflation** — fuzzy name matching on C++ qualified names was inflated by shared prefixes (`tflite::ops::*`), causing false positives.

v4 also restores the v2-style fallback for FCs where anchoring yields zero
results, recovering more rows than either v2 or v3.

### Normal commits — sampling v2

The 25,624 normal commits in `commit_info.csv` were sampled with a
complexity-matched protocol (up to 5 nearest normals per VCC in a 6-dim
feature space: `loc_changed`, `num_files_changed`, `num_functions_changed`,
`max_function_loc`, `max_function_complexity`, `sum_function_complexity`).
Reuse cap 5 per normal; per-repo cap `min(30%, 3 × repo_VCC_share)`. A
v3 unique-12D sampling variant was also explored and rejected — see
`_archive/` for those scripts.

---

## Coverage Statistics

**Ground truth** (Linux kernel mirrors excluded): 3,876 FC hashes,
6,347 VCC hashes.

| Layer | Coverage |
|-------|----------|
| v4 FC function coverage | ~65% |
| v4 VCC function coverage | 93.1% |
| v4 VCC file coverage | 93.5% |
| Normal function extraction | 59.6% have ≥1 function row (C/C++ filter) |
| SDLC features — issues | 75.5% of normals |
| SDLC features — PRs | 94.9% of normals |
| SDLC features — release tags | 39.9% of normals |
| Developer experience | 34,364 / 34,397 commits (99.90%); 5,784 unique developers |
| Author-in-ownership join (case-insensitive) | 98.9% among commits with ownership rows |

**Why coverage is not 100%:**

- Some repos failed to clone (private, deleted, or rate-limited at extraction time).
- Some commits touch only non-C/C++ files; the extractor parses C/C++ only.
- Some commits are merges with no direct file diff.
- Header-only changes are captured as hunks, lowering function-level VCC coverage.
- Email-only repos (no GitHub presence) have no SDLC export, flagged by `has_sdlc_data=0`.

---

## Recommended Usage for Graph Construction

The graph builder is in **`thesis/src/graph_builder.py`**, not in this
project. Load tables from `data_new/graph_ready_sampling_v2/` and the
engineered feature CSV.

```python
import pandas as pd
import ast

BASE = 'data_new/graph_ready_sampling_v2'

commits = pd.read_csv(f'{BASE}/commit_info.csv')
# function_info is 1.2 GB — pass usecols= or load in chunks if you don't
# need code text.
funcs = pd.read_csv(f'{BASE}/function_info.csv', low_memory=False)
hunks = pd.read_csv(f'{BASE}/hunk_info.csv')
files = pd.read_csv(f'{BASE}/file_info.csv')          # code already stripped
own = pd.read_csv(f'{BASE}/ownership.csv')             # 858 MB
devs = pd.read_csv(f'{BASE}/developer_info.csv')
ca   = pd.read_csv(f'{BASE}/commit_author.csv')

sdlc = pd.read_csv('data/graph_data/final_commit_level_features_full.csv')
# Label column: y_binary (1 = VCC, 0 = FC/normal).

gt = pd.read_csv('data/processed/cve_fc_vcc_mapping.csv')
gt['vcc_list'] = gt['vcc_hash'].apply(
    lambda v: ast.literal_eval(v) if isinstance(v, str) and v.startswith('[') else []
)
```

### Safe GNN feature columns

```python
# Function nodes (numeric — safe directly)
FN_NUMERIC = [
    'num_lines_of_code', 'complexity', 'token_count',
    'length', 'top_nesting_level', 'start_line', 'end_line',
]

# Function nodes (categorical — one-hot or embed)
FN_CATEGORICAL = [
    'function_change_type',  # MODIFY / ADD / DELETE / RENAME / REFACTOR
    'before_change',         # 'True' / 'False'
]

# DO NOT pass as GNN features:
#   commit_label       — encodes the label class
#   extraction_method  — pipeline metadata
#   code, code_before  — raw text; embed with a code model if needed
#   hash, name, filename — identifiers
```

### Filtering to vulnerable vs. fixed snapshots (VCC/FC subset only)

```python
vcc_pre   = funcs[(funcs['commit_label'] == 'VCC') & (funcs['before_change'] == 'True')]
fc_post   = funcs[(funcs['commit_label'] == 'FC')  & (funcs['before_change'] == 'False')]
```

### Combining function and hunk nodes

`hunk_info` already has `node_type = 'hunk'`. Add `node_type = 'function'`
to `function_info` before concatenating, and align column sets (function
has Option A columns that hunks don't).

---

## Ground Truth Mapping

**File:** `data/processed/cve_fc_vcc_mapping.csv`

| Column | Type | Description |
|--------|------|-------------|
| `cve_id` | str | CVE identifier (e.g. `CVE-2021-29524`) |
| `cwe_id` | str | CWE weakness category |
| `repo_url` | str | GitHub repository URL |
| `fc_hash` | str | 40-char SHA of the fix commit |
| `vcc_hash` | str | **Serialized Python list** of VCC hashes: `"['abc123', 'def456']"` — always parse with `ast.literal_eval`. A single CVE can have multiple VCC hashes (vulnerability introduced across several commits). |

**Linux kernel mirrors excluded from all analysis** (per ICVul convention):

- `https://github.com/torvalds/linux`
- `https://github.com/gregkh/linux`
- `https://github.com/mjg59/linux`
- `https://github.com/ruscur/linux`
