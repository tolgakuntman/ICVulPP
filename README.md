# ICVul++

ICVul++ is the **data extraction and dataset pipeline** for a master's thesis
on GNN-based just-in-time (JIT) commit-level vulnerability prediction. It
extends the ICVul dataset with the artifacts ICVul itself does not provide:

- vulnerability-introducing (VCC) code snapshots (ICVul ships only the fix),
- pre/post function-body representations for code-change modelling,
- developer identity, authorship, and file-ownership data,
- software-development-lifecycle context (issues, PRs, releases),
- a realistic non-vulnerable commit population (complexity-matched normals),
- commit-anchored temporal features with a strict no-look-ahead discipline.

The output is a set of CSV tables + embedding `.npy` files + normalized
feature CSVs, all under [`DATA_FINAL/`](DATA_FINAL/), consumed by the
sibling `thesis/` project for graph construction and GNN training.

For dataset structure, schemas, and conventions see [`DATASET.md`](DATASET.md).
Column-level schemas live in [`src/data_structure.py`](src/data_structure.py).

---

## TL;DR — verify the dataset on your machine in two commands

```bash
# 1. environment
conda env create -f environment.yml
conda activate icvul++

# 2. build the GNN node tables + normalize them (consumes DATA_FINAL/)
python src/create_gnn_node_tables.py
python src/normalize_gnn_node_features.py
```

You should see new files appear under
[`DATA_FINAL/features/`](DATA_FINAL/features/):
`function_info_gnn.csv`, `file_info_gnn.csv`, `hunk_info_gnn.csv`, and
their `*_normalized.csv` counterparts.

That confirms the dataset is intact and your environment works. Continue
below only if you want to reproduce earlier pipeline stages.

---

## Repository layout

```
ICVul++/
├── DATA_FINAL/              ← all inputs, intermediates, and outputs live here
│   ├── (root)               ← shipped graph-ready tables (commit_info.csv …)
│   ├── encodings/           ← shipped GraphCodeBERT + mpnet embeddings
│   ├── features/            ← shipped + reproducible normalized feature tables
│   ├── graphs/              ← downstream thesis-project graph outputs (.pt)
│   ├── processed/           ← ICVul-side prerequisites (cve_fc_vcc_mapping.csv,
│   │                          repository_info.csv)
│   ├── split_index.csv      ← train/val/test partition
│   └── perrepo_scaler_v2.json
├── src/                     ← extraction + Phase-2 scripts
├── scripts/                 ← orchestration + assembler scripts
├── .env.example             ← copy to .env and fill GITHUB_TOKEN
├── environment.yml          ← conda env spec
├── DATASET.md               ← dataset reference
└── README.md                ← this file
```

`DATA_FINAL/` is the **single source of truth** for both inputs and outputs.
No code references `data/`, `data_new/`, or absolute machine paths.

---

## Prerequisites

1. **Conda** (Miniconda or Anaconda) with Python 3.11 available.
2. **`DATA_FINAL/`** unpacked at the repo root. The dataset is **not** tracked
   in git (too large). Get it from the dataset link / archive you were sent,
   then place the folder so the layout matches the diagram above.
3. **A GitHub Personal Access Token**, only needed if you want to re-run the
   GitHub-API stages (PR / issues / release-tags / dev-experience extraction).
   Fine-grained PAT with `public_repo` (or classic `repo`) scope.
### Setup

```bash
# create env
conda env create -f environment.yml
conda activate icvul++

# (optional) configure your GitHub token
cp .env.example .env
# then edit .env and paste your PAT after GITHUB_TOKEN=
```

---

## Reproduction flow

The pipeline runs in four phases. **Phase 0** is already provided in
`DATA_FINAL/`; you only need to re-run later phases if you want to verify
or extend the dataset.

### Phase 0 — ICVul prerequisites (shipped, no action needed)

`DATA_FINAL/processed/` contains:
- `cve_fc_vcc_mapping.csv` — CVE → fix commit → VCC mapping (5,190 rows).
- `repository_info.csv` — repo metadata for all 847 repos (description,
  topics, stars, language, etc.).

These were produced upstream by the ICVul base dataset and ICVul++'s
`main.py` (steps 1–3). You **do not** need to re-run `main.py`.

### Phase 1 — Extraction (CVE → raw tables)

Heavy: clones every repo via PyDriller, walks git history, runs Lizard,
hits GitHub API. Hours of compute. Skip this phase unless you specifically
want to re-extract.

| Script                                                | Output                                              |
| ----------------------------------------------------- | --------------------------------------------------- |
| `python src/function_extraction_v4.py`                | `DATA_FINAL/v4/{file,function,hunk}_info_v4_chunk*.csv` |
| `python src/merge_v4.py`                              | `DATA_FINAL/v4/*_v4_merged.csv`                     |
| `python src/gapfill_v4.py`                            | appends gap-fills to the merged CSVs                |
| `python src/extract_normal_commits_v2.py --job-id 0`  | `DATA_FINAL/normals/extraction_shards/`             |
| `python scripts/merge_v2_shards.py`                   | `DATA_FINAL/normals/extraction_run/merged/`         |
| `python src/developer_experience_extraction.py …`     | `DATA_FINAL/dev_exp/jobs/job_NN/`                   |
| `python src/ownership_extraction.py`                  | `DATA_FINAL/ownership/`                             |
| `python src/pr_extraction_v3.py`                      | `DATA_FINAL/sdlc/pr_export_v3.csv`                  |
| `python src/issues_extraction_v2.py`                  | `DATA_FINAL/sdlc/issues_export.csv`                 |
| `python src/release_tags_extraction_v2.py`            | `DATA_FINAL/sdlc/release_tags_export.csv`           |
| `python src/fix_sdlc_filtering.py`                    | `DATA_FINAL/sdlc_filtered/*.csv`                    |
| `python src/compute_sdlc_features.py`                 | `DATA_FINAL/sdlc_features/*.csv`                    |

**Smoke test on one tiny repo** (recommended before launching the full run):

```bash
# v4 extraction on a 65 KB repo, 1 FC/VCC pair, ~2 s
python src/function_extraction_v4.py \
    --repo-url https://github.com/trgil/gilcc \
    --limit-pairs 1 --workers 1
```

### Phase 2 — Assembly (raw tables → graph-ready)

Stitches Phase-1 outputs into the seven graph-ready tables already shipped
in `DATA_FINAL/`. Needs the *_full.csv intermediates from Phase 1.

| Script                                            | What it does                                                                            |
| ------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `python scripts/create_full_tables.py`            | Merges normal-commit batches into `DATA_FINAL/graph_data/*_full.csv`                    |
| `python scripts/compute_sdlc_full_normal.py`      | Computes SDLC features for normals                                                      |
| `python scripts/compute_developer_info_normal.py` | Builds the developer_info_full table                                                    |
| `python scripts/compute_commit_author_normal.py`  | Builds the commit_author_full table                                                     |
| `python scripts/add_tag_window_features.py`       | Adds release-tag window features                                                        |
| `python scripts/patch_vcc_file_churn.py …`        | Patches VCC file-info churn                                                             |
| `python scripts/merge_to_graph_ready_v2.py`       | **Final assembler** — writes `DATA_FINAL/{commit_info,file_info,function_info,…}.csv`  |
| `python scripts/compute_dev_tables_v2.py`         | Builds `DATA_FINAL/{developer_info,commit_author}.csv`                                  |

### Phase 3 — Encoding & feature normalization

These scripts consume the **shipped** `DATA_FINAL/*.csv` tables; no Phase-1
outputs needed. Friends typically only need to re-run Phase 3.

```bash
# Phase 3a — text/code embeddings (downloads mpnet + GraphCodeBERT on first run)
python src/text_encoding/preprocess_text_v2.py        # ~5 s
python src/text_encoding/encode_text_v2.py            # 768-dim mpnet on signatures, descriptions, topics
python src/text_encoding/encode_code_gcb_v2.py        # 768-dim GraphCodeBERT on function bodies
python src/text_encoding/encode_hunk_v2.py            # both encoders on hunks
python src/text_encoding/fix_function_code_index_v2.py # post-process index

# Phase 3b — GNN node feature tables (this is the TL;DR step)
python src/create_gnn_node_tables.py                  # ~13 s on shipped data
python src/normalize_gnn_node_features.py             # ~9 s
```

Outputs:
- `DATA_FINAL/encodings/text/*_embeddings.npy` + `*_index.csv`
- `DATA_FINAL/encodings/code/*_embeddings.npy` + `*_index.csv`
- `DATA_FINAL/features/{function,file,hunk}_info_gnn.csv` (+ `_normalized.csv`)

---

## Where to find what

| Looking for                | Path                                                          |
| -------------------------- | ------------------------------------------------------------- |
| Final GNN tables           | `DATA_FINAL/{commit,file,function,hunk}_info.csv`             |
| Developer / authorship     | `DATA_FINAL/{developer_info,commit_author}.csv`               |
| Ownership windows          | `DATA_FINAL/ownership.csv`                                    |
| Text + code embeddings     | `DATA_FINAL/encodings/{text,code}/`                           |
| Normalized GNN features    | `DATA_FINAL/features/`                                        |
| Train / val / test split   | `DATA_FINAL/split_index.csv`                                  |
| Per-repo numeric scaler    | `DATA_FINAL/perrepo_scaler_v2.json`                           |
| CVE → FC → VCC ground truth| `DATA_FINAL/processed/cve_fc_vcc_mapping.csv`                 |
| Repo metadata              | `DATA_FINAL/processed/repository_info.csv`                    |
| Column schemas             | `src/data_structure.py`                                       |
| Full data documentation    | `DATASET.md`                                                  |

---

## Conventions worth knowing

- **`commit_label` ∈ `{VCC, FC, normal}`** in shipped tables. Extraction-time
  CSVs use `commit_type` with values `{VCC, FC}` only; the assembler renames
  the column and adds `normal`.
- **Pre/post function code uses two conventions** in the same
  `function_info.csv`. VCC/FC rows emit two rows per modified function
  (`before_change='True'` for the pre-body, `'False'` for the post-body),
  both in the `code` column. Normal commits emit a single row with `code`
  = post-body and `code_before` = pre-body. **Consumers must branch on
  `commit_label`** when resolving the (pre, post) pair. See `DATASET.md`.
- **`vcc_hash` in `cve_fc_vcc_mapping.csv`** is a serialized Python list
  string. Parse with `ast.literal_eval`.