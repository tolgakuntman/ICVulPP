"""
Encode function code with GraphCodeBERT — graph_ready_sampling_v2.

Encodes two columns from function_info.csv:
  - code       (after change)  → function_code_embeddings.npy
  - code_before (before change) → function_code_before_embeddings.npy

function_info.csv has ~27M rows — uses chunked loading + deduplication
to avoid re-encoding identical code strings, plus checkpointing every
CHECKPOINT_EVERY batches.

Outputs (graph_ready_sampling_v2/encodings/code/):
  function_code_embeddings.npy        + function_code_index.csv
  function_code_before_embeddings.npy + function_code_before_index.csv
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

if sys.stdout.encoding != "utf-8":
    sys.stdout = open(sys.stdout.fileno(), mode="w", encoding="utf-8", buffering=1)

ROOT    = os.path.join(os.path.dirname(__file__), "..", "..")
V2_DATA = os.path.join(ROOT, "data_new", "graph_ready_sampling_v2")  # shipped data
V2_OUT  = os.path.join(ROOT, "graph_ready_sampling_v2")              # encoding artifacts
OUT     = os.path.join(V2_OUT, "encodings", "code")
os.makedirs(OUT, exist_ok=True)

FN_CSV = os.path.join(V2_DATA, "function_info.csv")

MODEL_NAME       = "microsoft/graphcodebert-base"
BATCH_SIZE       = 64    # A100 can handle larger batches than V100
CHECKPOINT_EVERY = 200   # save checkpoint every N batches (~12800 rows)
MAX_TOKENS       = 512
MAX_CHARS        = 8000
CHUNK_SIZE       = 500_000


def log(msg):
    print(msg, flush=True)


def cls_pooling(model_output):
    return model_output.last_hidden_state[:, 0, :]


def load_and_dedup(code_col):
    """Load function_info.csv in chunks, extract (hash, name, filename, <code_col>),
    drop null/empty code, deduplicate by code content."""
    log(f"Loading {FN_CSV} — column: {code_col}  (chunked)")
    usecols = ["hash", "name", "filename", code_col]
    rows = []
    n_total = 0
    chunk_num = 0
    for chunk in pd.read_csv(FN_CSV, usecols=usecols, chunksize=CHUNK_SIZE):
        chunk_num += 1
        n_total += len(chunk)
        chunk = chunk.dropna(subset=[code_col])
        chunk = chunk[chunk[code_col].str.strip() != ""]
        rows.append(chunk)
        if chunk_num % 10 == 0:
            log(f"  Read {n_total:,} rows so far ...")

    df = pd.concat(rows, ignore_index=True)
    log(f"  Total rows loaded  : {n_total:,}")
    log(f"  Non-null code rows : {len(df):,}")

    # Deduplicate by code content to avoid re-encoding identical strings.
    # Keep the first occurrence; store an index so we can broadcast later.
    df["_code_str"] = df[code_col].str[:MAX_CHARS]
    df = df.drop_duplicates(subset=["_code_str"]).reset_index(drop=True)
    log(f"  After dedup        : {len(df):,}  (unique code strings)")
    return df


def encode_code(df, code_col, out_stem):
    emb_path  = os.path.join(OUT, f"{out_stem}_embeddings.npy")
    idx_path  = os.path.join(OUT, f"{out_stem}_index.csv")
    ckpt_path = os.path.join(OUT, f"{out_stem}_ckpt.npy")
    ckpt_idx  = os.path.join(OUT, f"{out_stem}_ckpt_idx.csv")

    log(f"\n{'='*60}")
    log(f"Encoding: {out_stem}  ({len(df):,} unique code strings)")

    if os.path.exists(emb_path) and os.path.exists(idx_path):
        emb = np.load(emb_path)
        log(f"  SKIPPED (already exists)  shape {emb.shape}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(8)
    log(f"  device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()
    model.to(device)

    codes = df["_code_str"].tolist()
    total = len(codes)

    # Resume from checkpoint if present
    start_idx = 0
    all_embeddings = []
    all_indices    = []

    if os.path.exists(ckpt_path) and os.path.exists(ckpt_idx):
        ckpt_emb = np.load(ckpt_path)
        ckpt_df  = pd.read_csv(ckpt_idx)
        if len(ckpt_emb) == len(ckpt_df) and len(ckpt_emb) > 0:
            all_embeddings.append(ckpt_emb)
            all_indices.append(ckpt_df)
            start_idx = len(ckpt_emb)
            log(f"  Resumed from checkpoint at row {start_idx:,}")

    batches_since_ckpt = 0
    log(f"  Encoding from row {start_idx:,} / {total:,} ...")

    for batch_start in range(start_idx, total, BATCH_SIZE):
        batch_end   = min(batch_start + BATCH_SIZE, total)
        batch_codes = codes[batch_start:batch_end]

        enc = tokenizer(
            batch_codes,
            max_length=MAX_TOKENS,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            out = model(**enc)

        emb = cls_pooling(out).cpu().numpy().astype("float32")
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(norms, 1e-12)

        all_embeddings.append(emb)
        all_indices.append(df.iloc[batch_start:batch_end][["hash", "name", "filename"]])

        batches_since_ckpt += 1
        if batches_since_ckpt >= CHECKPOINT_EVERY:
            merged_emb = np.vstack(all_embeddings)
            merged_idx = pd.concat(all_indices, ignore_index=True)
            np.save(ckpt_path, merged_emb)
            merged_idx.to_csv(ckpt_idx, index=False)
            log(f"  checkpoint saved at row {batch_end:,}/{total:,}")
            batches_since_ckpt = 0

        if batch_start % 50_000 < BATCH_SIZE:
            log(f"  progress: {batch_end:,}/{total:,}  ({100*batch_end/total:.1f}%)")

    log("  Finalizing ...")
    final_emb = np.vstack(all_embeddings)
    final_idx = pd.concat(all_indices, ignore_index=True)

    np.save(emb_path, final_emb)
    final_idx.to_csv(idx_path, index=False)
    log(f"  Saved: {emb_path}  shape={final_emb.shape}")
    log(f"  Saved: {idx_path}  rows={len(final_idx):,}")

    for p in [ckpt_path, ckpt_idx]:
        if os.path.exists(p):
            os.remove(p)
    log("  Done.")

    # Free GPU memory before next encoding run
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    # ── code (after change) ──────────────────────────────────────────────────
    df_code = load_and_dedup("code")
    encode_code(df_code, "code", "function_code")
    del df_code

    # ── code_before (before change) ─────────────────────────────────────────
    df_before = load_and_dedup("code_before")
    encode_code(df_before, "code_before", "function_code_before")
    del df_before

    log("\nAll code encoding complete.")
