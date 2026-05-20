"""
Fix: broadcast function_code / function_code_before embeddings to ALL function_info rows.

The original encode_code_gcb_v2.py deduplicated by code content before encoding,
so the saved index only covers 224,895 / 178,348 rows out of 334,425 in function_info.
Functions with identical code to an already-encoded function are missing from the index.

This script builds a FULL index with an `emb_idx` column that maps every function_info
row (with non-null code) to its row in the .npy embedding matrix.

Outputs (graph_ready_sampling_v2/encodings/code/):
  function_code_full_index.csv        — hash, name, filename, emb_idx
  function_code_before_full_index.csv — hash, name, filename, emb_idx
"""

import os
import sys
import numpy as np
import pandas as pd

if sys.stdout.encoding != "utf-8":
    sys.stdout = open(sys.stdout.fileno(), mode="w", encoding="utf-8", buffering=1)

ROOT     = os.path.join(os.path.dirname(__file__), "..", "..")
V2_DATA  = os.path.join(ROOT, "data_new", "graph_ready_sampling_v2")  # shipped data
V2_OUT   = os.path.join(ROOT, "graph_ready_sampling_v2")              # encoding artifacts
FN_CSV   = os.path.join(V2_DATA, "function_info.csv")
CODE_DIR = os.path.join(V2_OUT,  "encodings", "code")
MAX_CHARS = 8000


def log(msg):
    print(msg, flush=True)


def build_full_index(code_col, partial_idx_path, emb_path, out_path):
    log(f"\n{'='*60}")
    log(f"Building full index for: {code_col}")
    log(f"  Partial index : {partial_idx_path}")
    log(f"  Embeddings    : {emb_path}")

    if not os.path.exists(partial_idx_path) or not os.path.exists(emb_path):
        log("  ERROR: partial index or embeddings not found — skipping.")
        return

    if os.path.exists(out_path):
        existing = pd.read_csv(out_path)
        log(f"  SKIPPED (already exists, {len(existing):,} rows)")
        return

    # Load partial index — rows are in embedding order (row i → emb row i)
    df_partial = pd.read_csv(partial_idx_path, usecols=["hash", "name", "filename"])
    df_partial["emb_idx"] = df_partial.index
    n_emb = len(df_partial)
    log(f"  Partial index rows  : {n_emb:,}  (= embedding matrix rows)")

    emb = np.load(emb_path, mmap_mode="r")
    assert emb.shape[0] == n_emb, f"Mismatch: emb {emb.shape[0]} vs index {n_emb}"
    log(f"  Embedding shape     : {emb.shape}")

    # Load full function_info — only need key + code column
    log(f"  Loading function_info.csv ({code_col}) ...")
    df_full = pd.read_csv(FN_CSV, usecols=["hash", "name", "filename", code_col])
    n_orig = len(df_full)
    df_full = df_full.dropna(subset=[code_col]).copy()
    df_full = df_full[df_full[code_col].str.strip() != ""].copy()
    df_full["_code_key"] = df_full[code_col].str[:MAX_CHARS]
    log(f"  function_info rows  : {n_orig:,}  →  non-null code: {len(df_full):,}")

    # Step 1: direct join — rows that appear in the partial index
    df_full["_row_id"] = range(len(df_full))
    df_merged = df_full.merge(
        df_partial[["hash", "name", "filename", "emb_idx"]],
        on=["hash", "name", "filename"],
        how="left",
    )
    direct_hits = df_merged["emb_idx"].notna().sum()
    log(f"  Direct matches      : {direct_hits:,}")

    # Step 2: for unmatched rows, map via code content
    # Build code_key → emb_idx from the partial index rows
    df_encoded_with_code = df_full[["hash", "name", "filename", "_code_key"]].merge(
        df_partial[["hash", "name", "filename", "emb_idx"]],
        on=["hash", "name", "filename"],
        how="inner",
    )
    # Some (hash,name,filename) combos may appear multiple times in df_full if
    # there are duplicates on those keys — take first emb_idx per code_key
    code_to_emb = (
        df_encoded_with_code
        .drop_duplicates(subset=["_code_key"])
        .set_index("_code_key")["emb_idx"]
        .to_dict()
    )
    log(f"  Unique code keys in encoded set: {len(code_to_emb):,}")

    mask_missing = df_merged["emb_idx"].isna()
    df_merged.loc[mask_missing, "emb_idx"] = (
        df_merged.loc[mask_missing, "_code_key"].map(code_to_emb)
    )
    indirect_hits = (df_merged["emb_idx"].notna().sum()) - direct_hits
    log(f"  Indirect matches    : {indirect_hits:,}  (via code content)")

    still_missing = df_merged["emb_idx"].isna().sum()
    log(f"  Still missing       : {still_missing:,}  (unexpected — investigate if > 0)")

    # Save full index
    out = df_merged[["hash", "name", "filename", "emb_idx"]].dropna(subset=["emb_idx"]).copy()
    out["emb_idx"] = out["emb_idx"].astype(int)
    out.to_csv(out_path, index=False)
    log(f"  Saved full index    : {out_path}  ({len(out):,} rows)")


if __name__ == "__main__":
    build_full_index(
        code_col="code",
        partial_idx_path=os.path.join(CODE_DIR, "function_code_index.csv"),
        emb_path=os.path.join(CODE_DIR, "function_code_embeddings.npy"),
        out_path=os.path.join(CODE_DIR, "function_code_full_index.csv"),
    )
    build_full_index(
        code_col="code_before",
        partial_idx_path=os.path.join(CODE_DIR, "function_code_before_index.csv"),
        emb_path=os.path.join(CODE_DIR, "function_code_before_embeddings.npy"),
        out_path=os.path.join(CODE_DIR, "function_code_before_full_index.csv"),
    )
    log("\nDone. Use *_full_index.csv (not *_index.csv) when building the GNN graph.")
