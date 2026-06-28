"""
create_gnn_node_tables.py
-------------------------
Creates clean GNN node feature tables from the shipped v2 dataset.

Rules:
  - Drop leakage columns (columns that encode or proxy the label)
  - Drop text/code blobs (handled by embeddings, not node features)
  - Keep all numeric features and node identity keys (hash, name, filename)
  - Keep function_change_type in function_info (legitimate at the function level)
  - commit_label is dropped everywhere (IS the label class)

Inputs (data_new/graph_ready_sampling_v2/):
  function_info.csv          (334k rows; v4 VCC/FC + v2 normal shards merged)
  hunk_info.csv              (95k fallback nodes; node_type='hunk')
  file_info.csv              (200k file rows; code columns already stripped)
  commit_info.csv            (34,397 sampled commits — used as the valid hash set)

Outputs (graph_ready_sampling_v2/features/):
  function_info_gnn.csv
  hunk_info_gnn.csv
  file_info_gnn.csv
"""

import pandas as pd
from pathlib import Path

ROOT    = Path(__file__).resolve().parents[1]
V2_DATA = ROOT / "DATA_FINAL"                       # shipped graph-ready CSVs at root
V2_OUT  = ROOT / "DATA_FINAL"                       # artifacts also live under DATA_FINAL
OUT_DIR = V2_OUT / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Valid hash set = the 34,397 sampled commits (VCC + FC + normal)
valid_hashes = set(
    pd.read_csv(V2_DATA / "commit_info.csv", usecols=["hash"])["hash"].dropna()
)
print(f"Loaded {len(valid_hashes):,} valid hashes from commit_info\n")


# ── 1. function_info ─────────────────────────────────────────────────────────
print("=" * 60)
print("[1] function_info_gnn.csv")
print("=" * 60)

fn = pd.read_csv(V2_DATA / "function_info.csv", low_memory=False)
print(f"  Input:  {fn.shape[0]:,} rows x {fn.shape[1]} cols")

DROP_FN = [
    "commit_label",       # IS the label class
    "extraction_method",  # HARD LEAKAGE: cross_file/fallback=100% VCC; pipeline metadata
    "code",               # text blob — handled by GraphCodeBERT embeddings
    "code_before",        # text blob — handled by embeddings
    "signature",          # text — handled by SentenceTransformer embeddings
    "parameters",         # text, mostly null
]
fn_gnn = fn.drop(columns=[c for c in DROP_FN if c in fn.columns])

# Filter to valid hashes only
fn_gnn = fn_gnn[fn_gnn["hash"].isin(valid_hashes)].reset_index(drop=True)

print(f"  Dropped: {[c for c in DROP_FN if c in fn.columns]}")
print(f"  Output: {fn_gnn.shape[0]:,} rows x {fn_gnn.shape[1]} cols")
print(f"  Columns kept: {fn_gnn.columns.tolist()}")

out = OUT_DIR / "function_info_gnn.csv"
fn_gnn.to_csv(out, index=False)
print(f"  Saved -> {out}\n")


# ── 2. hunk_info ──────────────────────────────────────────────────────────────
print("=" * 60)
print("[2] hunk_info_gnn.csv")
print("=" * 60)

hi = pd.read_csv(V2_DATA / "hunk_info.csv", low_memory=False)
print(f"  Input:  {hi.shape[0]:,} rows x {hi.shape[1]} cols")

DROP_HN = [
    "commit_label",           # IS the label class
    "before_change",          # HARD LEAKAGE for hunks: False=100% FC
    "function_change_type",   # HARD LEAKAGE for hunks: ADD/RENAME/DELETE VCC-exclusive
    "extraction_method",      # 100% null
    "parameters",             # 100% null
    "node_type",              # all='hunk', zero variance
    "code",                   # text blob — handled by GraphCodeBERT embeddings
    "signature",              # text — handled by SentenceTransformer embeddings
]
hi_gnn = hi.drop(columns=[c for c in DROP_HN if c in hi.columns])
hi_gnn = hi_gnn[hi_gnn["hash"].isin(valid_hashes)].reset_index(drop=True)

print(f"  Dropped: {[c for c in DROP_HN if c in hi.columns]}")
print(f"  Output: {hi_gnn.shape[0]:,} rows x {hi_gnn.shape[1]} cols")
print(f"  Columns kept: {hi_gnn.columns.tolist()}")

out = OUT_DIR / "hunk_info_gnn.csv"
hi_gnn.to_csv(out, index=False)
print(f"  Saved -> {out}\n")


# ── 3. file_info ──────────────────────────────────────────────────────────────
print("=" * 60)
print("[3] file_info_gnn.csv")
print("=" * 60)

# Shipped file_info already has code columns stripped (diff, diff_parsed,
# code_before, code_after dropped by the assembler). It's small (~29 MB).
fi = pd.read_csv(V2_DATA / "file_info.csv", low_memory=False)
print(f"  Input:  {fi.shape[0]:,} rows x {fi.shape[1]} cols")

# Filter to valid hashes
fi = fi[fi["hash"].isin(valid_hashes)].reset_index(drop=True)
print(f"  After hash filter: {fi.shape[0]:,} rows")

# Deduplicate on (hash, filename) keeping max num_lines_of_code
if "num_lines_of_code" in fi.columns:
    fi = fi.sort_values("num_lines_of_code", ascending=False)
fi = fi.drop_duplicates(subset=["hash", "filename"], keep="first").reset_index(drop=True)
print(f"  After dedup (hash, filename): {fi.shape[0]:,} rows")

DROP_FI = [
    "commit_label",   # IS the label class
    "change_type",    # HARD LEAKAGE: 'MODIFIED'=100% VCC
    # Code columns absent in shipped table; listed for documentation:
    "code_after", "code_before", "diff", "diff_parsed",
]
fi_gnn = fi.drop(columns=[c for c in DROP_FI if c in fi.columns])
print(f"  Dropped: {[c for c in DROP_FI if c in fi.columns]}")
print(f"  Output: {fi_gnn.shape[0]:,} rows x {fi_gnn.shape[1]} cols")
print(f"  Columns kept: {fi_gnn.columns.tolist()}")

out = OUT_DIR / "file_info_gnn.csv"
fi_gnn.to_csv(out, index=False)
print(f"  Saved -> {out}\n")


# ── summary ───────────────────────────────────────────────────────────────────
print("=" * 60)
print("Done. GNN node feature tables in", OUT_DIR)
print(f"  function_info_gnn.csv  : {fn_gnn.shape}")
print(f"  hunk_info_gnn.csv      : {hi_gnn.shape}")
print(f"  file_info_gnn.csv      : {fi_gnn.shape}")
print("=" * 60)
