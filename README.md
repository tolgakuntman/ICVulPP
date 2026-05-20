# ICVul++

ICVul++ is the **data extraction and dataset pipeline** for a master's thesis on
GNN-based just-in-time (JIT) commit-level vulnerability prediction. It extends
the ICVul dataset with the artifacts ICVul itself does not provide:

- vulnerability-introducing (VCC) code snapshots (ICVul only stores the fix),
- pre/post function-body representation for code-change modelling,
- developer identity, authorship, and file-ownership data,
- software-development-lifecycle context (issues, PRs, releases),
- a realistic non-vulnerable commit population (complexity-matched normals),
- commit-anchored temporal features with a strict no-look-ahead discipline.

The output is a set of CSV tables consumed by the downstream graph-construction
project at `thesis/src/graph_builder.py`. **Do data work here; do graph
construction and GNN training in the sibling `thesis/` project.**

For dataset structure, schemas, conventions, and coverage statistics see
[`DATASET.md`](DATASET.md). Column-level schemas live in
[`src/data_structure.py`](src/data_structure.py).

---

## Quick Start

```bash
conda env create -f environment.yml          # creates the icvul++ env
conda activate icvul++
```

The shipped GNN dataset lives at:

```
data_new/graph_ready_sampling_v2/
  commit_info.csv          # 34,397 commits (VCC + FC + normal)
  function_info.csv        # 334,425 function nodes (~1.2 GB)
  file_info.csv            # 200,291 file rows
  hunk_info.csv            # 94,764 fallback nodes
  ownership.csv            # 3,215,378 ownership records (858 MB)
  commit_author.csv        # 44,249 commit→developer edges
  developer_info.csv       # 44,249 per-commit dev experience rows
```

Engineered SDLC features (`pr_count`, `issue_open_at_anchor`,
`pr_to_issue_open_ratio_90d`, …) and the `y_binary` label are in
`data/graph_data/final_commit_level_features_full.csv`.

Ground truth (CVE → FC → list-of-VCCs) is in
`data/processed/cve_fc_vcc_mapping.csv`. `vcc_hash` is a serialized
Python list string; parse with `ast.literal_eval`.

---

## Project Structure

```
src/                                 # Extraction + dataset construction
  main.py                            # Steps 1-3: repo info, CVE-FC-VCC mapping, ESC filter
  vcc_extraction.py                  # SZZ-style VCC discovery + commit metadata (PyDriller)
  commit_extraction.py
  function_extraction_v4.py          # Function extraction: FC-anchored, cross-file, fallback
  function_extraction_v2.py          # Legacy v2 extraction; used by retry_missing_commits
  merge_v4.py / gapfill_v4.py / retry_missing_commits.py    # v4 chain
  developer_experience_extraction.py # Per-commit time-bounded dev features (bare-clone git log)
  ownership_extraction.py            # Per-file ownership windows (30 / 90 / 180 days)
  pr_extraction_v3.py                # GitHub PR raw export
  issues_extraction_v2.py            # GitHub issue raw export
  release_tags_extraction_v2.py      # GitHub release-tag raw export
  fix_sdlc_filtering.py + compute_sdlc_features.py    # SDLC VCC-expansion fix + features
  extract_normal_commits_v2.py       # v2 normal-commit extraction (20-shard VSC)
  data_structure.py                  # Authoritative column schemas (extraction + graph-ready)

src/text_encoding/                   # Phase 2 — text & code embeddings (consumes v2 dataset)
  preprocess_text_v2.py              # Clean signatures, commit messages, repo metadata
  encode_text_v2.py                  # all-mpnet-base-v2 → 768-dim text embeddings
  encode_code_gcb_v2.py              # GraphCodeBERT → function code embeddings
  encode_hunk_v2.py                  # Hunk text + code embeddings
  fix_function_code_index_v2.py      # Repair function code embedding index

src/                                 # Phase 2 (cont.)
  create_gnn_node_tables.py          # Strip leakage cols → GNN-ready function/file/hunk tables
  normalize_gnn_node_features.py     # log1p + StandardScaler

src/utils/                           # Validation utilities (standalone scripts)
  survey_numeric.py                  # Tabular numeric feature survey
  validate_gcb_100.py                # Spot-check GraphCodeBERT embeddings (100 samples)
  validate_norm_100.py               # Spot-check normalization (100 samples per file)

scripts/                             # Orchestrators + final assembler
  merge_v2_shards.py                 # Merge VSC v2 normal-extraction shards
  orchestrate_matched_sampling_shards.py + merge_and_analyze_candidates.py
  merge_to_graph_ready_v2.py         # ← FINAL ASSEMBLER → graph_ready_sampling_v2/
  compute_dev_tables_v2.py           # Build graph-ready developer_info + commit_author
  shard_dev_experience.py + dev_experience_merge_and_check.py + add_cross_repo_dev_features.py
  create_full_tables.py + merge_normal_commits.py       # Upstream *_full.csv tables
  compute_sdlc_full_normal.py + compute_developer_info_normal.py + compute_commit_author_normal.py
  add_tag_window_features.py + patch_vcc_file_churn.py  # Feature add-ons / Phase 2 fixes
  prepare_sharing_tables.py          # → data_new/sharing/ (code-stripped deliverable)
  GNN_Tutorial_Comprehensive.ipynb   # GNN tutorial (educational reference)
  cve_filtering.ipynb                # Documents the ICVul filtering convention

data/                                # Upstream + raw inputs (gitignored)
  processed/                         # cve_fc_vcc_mapping.csv + ground truth
  graph_data/                        # *_full.csv tables consumed by the assembler
  sdlc_raw/                          # Raw GitHub exports (issues, PRs, tags)
  raw/                               # Original CVE inputs

data_new/                            # Final + reference outputs (gitignored)
  graph_ready_sampling_v2/           # ← SINGLE SOURCE OF TRUTH for graph construction
  processed_v4_fixed/                # Production v4 VCC/FC tables (sub-deliverable)
  processed/                         # final_cves.csv + repo metadata
  sharing/                           # Code-stripped tables for external sharing
  sampling_analysis_v3_unique_vs_v2_v1/  # Provenance for the v3-vs-v2 sampling decision

graph_ready_sampling_v2/             # Phase-2 artifacts (encodings, normalized features)
  encodings/text/                    # all-mpnet-base-v2 embeddings + reports
  encodings/code/                    # GraphCodeBERT embeddings
  features/                          # Normalized GNN node tables
  analyze_all.py                     # End-to-end output sanity check

environment.yml                      # Conda env spec
_archive/                            # Superseded scripts + dead experiments (gitignored)
```

---

## Pipeline at a Glance

```
 ICVul ground truth                    ICVul++ additions
 ─────────────────                     ──────────────────
 CVE → FC hash                         repo bare-clones
 FC → VCC hash(es)                          │
        │                                   ▼
        ▼                              commit_info  ◀── git / PyDriller
  cve_fc_vcc_mapping                        │
                                            ▼
                              file_info + function_info + hunk_info   (v4 VCC/FC)
                                            │
                            ┌─ commit_author ── developer_info        (point-in-time experience)
                            │
                            ├─ ownership_window                       (blame + 30/90/180-d activity)
                            │
                            ├─ PR / issue / release-tag features      (engineered SDLC context)
                            │
                            └─ complexity-matched normal commits      (v2 sampling, negatives)

                                            ▼
                       data_new/graph_ready_sampling_v2/   (consumed by thesis/graph_builder)

                                            ▼
                       phase 2: GraphCodeBERT + mpnet embeddings, log1p + StandardScaler
                       → graph_ready_sampling_v2/encodings/  +  features/
```

Detailed pipeline notes (per-phase scripts, conventions, edge cases) are in
[`DATASET.md`](DATASET.md).

---

## Data Versioning

### Function extraction

| Version | Status | Notes |
|---|---|---|
| v2 | Legacy (used as fallback by `retry_missing_commits.py`) | FC functions only |
| v3 | Superseded, archived | Cross-file and namespace-matching bugs |
| **v4** | **Production** | FC-anchored + cross-file + fallback; 74k VCC/FC rows |
| v5 | Experimental, not shipped (archived) | Never adopted |

### Normal-commit sampling

| Version | Status | Notes |
|---|---|---|
| v1 | Used as the candidate pool for v2 | Repo+time stratified, 31,513 normals |
| **v2 matched** | **Final dataset** | Complexity-matched against VCCs; 25,624 selected |
| v3 unique-12D | Evaluated, rejected (archived) | Did not justify the coverage drop |

---

## Conventions

- **`commit_label` ∈ {`VCC`, `FC`, `normal`}** in shipped tables. Extraction-time
  files use `commit_type` with values `{VCC, FC}` only; the assembler renames
  the field and adds `normal`. See `src/data_structure.py` for the two tiers.
- **Pre/post function code uses two conventions in the same table.** VCC/FC
  emit two rows per modified function (`before_change='True'` for the pre-body,
  `'False'` for the post-body), both in the `code` column. Normal commits emit
  a single row with `code` = post and `code_before` = pre. Consumers (graph
  builder) must branch on `commit_label` when resolving each function's
  `(code_before, code_after)`. See `DATASET.md` for full details.
- **Never use `commit_label`, `commit_type`, or `extraction_method` as GNN
  features** — `commit_label`/`commit_type` encode the label class;
  `extraction_method` is pipeline metadata.
- **Large CSVs require `usecols=` or chunked reads:** `function_info.csv`
  (~1.2 GB), `ownership.csv` (~858 MB), `file_info_v4_merged.csv` (~1.9 GB).
- **`vcc_hash` is a serialized Python list string** in
  `cve_fc_vcc_mapping.csv` — parse with `ast.literal_eval`.

---

## Relationship to the `thesis/` project

`ICVul++/` ends at the CSV tables in `data_new/graph_ready_sampling_v2/`
(plus the phase-2 embeddings and normalized features in
`graph_ready_sampling_v2/`). The graph builder, GNN training loop, and
evaluation live in the sibling `thesis/` project. The two repos are
intentionally separate so the data side and the modelling side evolve
independently.
