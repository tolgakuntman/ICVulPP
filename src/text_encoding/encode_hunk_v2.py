"""
Encode hunk_info for graph_ready_sampling_v2.

Two encoding passes:
  1. Hunk signatures  →  all-mpnet-base-v2  (768-dim)
  2. Hunk code        →  GraphCodeBERT      (768-dim, L2-normalized)

hunk_info.csv has ~94K rows and no code_before column (hunks represent
the change itself, not a before/after pair).

Outputs (graph_ready_sampling_v2/encodings/):
  text/hunk_signature_embeddings.npy    + hunk_signature_index.csv
  code/hunk_code_embeddings.npy         + hunk_code_index.csv
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer

if sys.stdout.encoding != "utf-8":
    sys.stdout = open(sys.stdout.fileno(), mode="w", encoding="utf-8", buffering=1)

ROOT     = os.path.join(os.path.dirname(__file__), "..", "..")
V2_DATA  = os.path.join(ROOT, "data_new", "graph_ready_sampling_v2")  # shipped data
V2_OUT   = os.path.join(ROOT, "graph_ready_sampling_v2")              # encoding artifacts
HK_CSV   = os.path.join(V2_DATA, "hunk_info.csv")
TEXT_OUT = os.path.join(V2_OUT,  "encodings", "text")
CODE_OUT = os.path.join(V2_OUT,  "encodings", "code")
PROC_DIR = os.path.join(TEXT_OUT, "processed")
os.makedirs(TEXT_OUT, exist_ok=True)
os.makedirs(CODE_OUT, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)

TEXT_MODEL  = "all-mpnet-base-v2"
CODE_MODEL  = "microsoft/graphcodebert-base"
TEXT_BATCH  = 512
CODE_BATCH  = 64
MAX_TOKENS  = 512
MAX_CHARS   = 8000
CKPT_EVERY  = 200    # checkpoint every N code batches

report_lines = []

def log(msg):
    print(msg, flush=True)
    report_lines.append(msg)


# ─────────────────────────────────────────────────────────────────────────────
# PART 1: Hunk signatures — all-mpnet-base-v2
# ─────────────────────────────────────────────────────────────────────────────
log("=" * 60)
log("PART 1: Hunk signatures (all-mpnet-base-v2)")
log("=" * 60)

sig_emb_path = os.path.join(TEXT_OUT, "hunk_signature_embeddings.npy")
sig_idx_path = os.path.join(TEXT_OUT, "hunk_signature_index.csv")
sig_clean_path = os.path.join(PROC_DIR, "hunk_signature_clean.csv")

if os.path.exists(sig_emb_path) and os.path.exists(sig_idx_path):
    emb = np.load(sig_emb_path)
    log(f"SKIPPED (already exists)  shape {emb.shape}")
else:
    # Preprocess
    log("Loading hunk_info.csv ...")
    df_hunk = pd.read_csv(HK_CSV, usecols=["hash", "name", "filename", "signature"])
    log(f"  Total rows        : {len(df_hunk):,}")

    null_mask = df_hunk["signature"].isna() | (df_hunk["signature"].str.strip() == "")
    log(f"  Null/empty sigs   : {null_mask.sum():,}")
    df_hunk = df_hunk[~null_mask].copy()
    df_hunk["row_idx"] = df_hunk.index
    df_hunk["text"]    = df_hunk["signature"].str.strip()

    long_mask = df_hunk["text"].str.len() > 512
    log(f"  Long (>512 chars) : {long_mask.sum():,}  (truncated by tokenizer)")
    log(f"  Rows to encode    : {len(df_hunk):,}")

    df_hunk[["hash", "name", "filename", "row_idx", "text"]].to_csv(sig_clean_path, index=False)

    # Encode
    log(f"\nLoading model: {TEXT_MODEL}")
    t0 = time.time()
    text_model = SentenceTransformer(TEXT_MODEL)
    log(f"Model loaded in {time.time()-t0:.1f}s")

    texts = df_hunk["text"].tolist()
    t0 = time.time()
    embeddings = text_model.encode(
        texts,
        batch_size=TEXT_BATCH,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    ).astype("float32")
    elapsed = time.time() - t0
    log(f"Encoded {len(embeddings):,} hunk signatures in {elapsed:.1f}s  shape={embeddings.shape}")

    nan_count = int(np.isnan(embeddings).sum())
    log(f"NaN values: {nan_count}")
    assert nan_count == 0, "NaN in hunk signature embeddings!"

    np.save(sig_emb_path, embeddings)
    df_hunk[["hash", "name", "filename", "row_idx"]].reset_index(drop=True).to_csv(sig_idx_path, index=False)
    log(f"Saved: {sig_emb_path}")
    log(f"Saved: {sig_idx_path}")

    del text_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────
# PART 2: Hunk code — GraphCodeBERT
# ─────────────────────────────────────────────────────────────────────────────
log("")
log("=" * 60)
log("PART 2: Hunk code (GraphCodeBERT)")
log("=" * 60)

code_emb_path  = os.path.join(CODE_OUT, "hunk_code_embeddings.npy")
code_idx_path  = os.path.join(CODE_OUT, "hunk_code_index.csv")
ckpt_emb_path  = os.path.join(CODE_OUT, "hunk_code_ckpt.npy")
ckpt_idx_path  = os.path.join(CODE_OUT, "hunk_code_ckpt_idx.csv")

if os.path.exists(code_emb_path) and os.path.exists(code_idx_path):
    emb = np.load(code_emb_path)
    log(f"SKIPPED (already exists)  shape {emb.shape}")
else:
    log("Loading hunk_info.csv — code column ...")
    df_code = pd.read_csv(HK_CSV, usecols=["hash", "name", "filename", "code"])
    n_orig = len(df_code)
    df_code = df_code.dropna(subset=["code"]).copy()
    df_code = df_code[df_code["code"].str.strip() != ""].copy()
    df_code = df_code.reset_index(drop=True)
    log(f"  Total rows        : {n_orig:,}")
    log(f"  Non-null code     : {len(df_code):,}")

    n_truncated = (df_code["code"].str.len() > MAX_CHARS).sum()
    log(f"  Pre-truncated     : {n_truncated:,}  (to {MAX_CHARS} chars)")
    codes = [c[:MAX_CHARS] for c in df_code["code"].tolist()]
    total = len(codes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(8)
    log(f"Loading model: {CODE_MODEL}  (device: {device})")
    tokenizer = AutoTokenizer.from_pretrained(CODE_MODEL)
    model = AutoModel.from_pretrained(CODE_MODEL)
    model.eval()
    model.to(device)

    # Resume from checkpoint if present
    start_idx      = 0
    all_embeddings = []
    all_indices    = []

    if os.path.exists(ckpt_emb_path) and os.path.exists(ckpt_idx_path):
        ckpt_emb = np.load(ckpt_emb_path)
        ckpt_idx = pd.read_csv(ckpt_idx_path)
        if len(ckpt_emb) == len(ckpt_idx) and len(ckpt_emb) > 0:
            all_embeddings.append(ckpt_emb)
            all_indices.append(ckpt_idx)
            start_idx = len(ckpt_emb)
            log(f"Resumed from checkpoint at row {start_idx:,}")

    batches_since_ckpt = 0
    log(f"Encoding {total:,} hunk code rows (start_idx={start_idx:,}) ...")

    for batch_start in range(start_idx, total, CODE_BATCH):
        batch_end   = min(batch_start + CODE_BATCH, total)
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

        emb = out.last_hidden_state[:, 0, :].cpu().numpy().astype("float32")
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.maximum(norms, 1e-12)

        all_embeddings.append(emb)
        all_indices.append(df_code.iloc[batch_start:batch_end][["hash", "name", "filename"]])

        batches_since_ckpt += 1
        if batches_since_ckpt >= CKPT_EVERY:
            merged_emb = np.vstack(all_embeddings)
            merged_idx = pd.concat(all_indices, ignore_index=True)
            np.save(ckpt_emb_path, merged_emb)
            merged_idx.to_csv(ckpt_idx_path, index=False)
            log(f"  checkpoint saved at row {batch_end:,}/{total:,}")
            batches_since_ckpt = 0

        if batch_start % 10_000 < CODE_BATCH:
            log(f"  progress: {batch_end:,}/{total:,}  ({100*batch_end/total:.1f}%)")

    log("Finalizing ...")
    final_emb = np.vstack(all_embeddings)
    final_idx = pd.concat(all_indices, ignore_index=True)

    np.save(code_emb_path, final_emb)
    final_idx.to_csv(code_idx_path, index=False)
    log(f"Saved: {code_emb_path}  shape={final_emb.shape}")
    log(f"Saved: {code_idx_path}  rows={len(final_idx):,}")

    for p in [ckpt_emb_path, ckpt_idx_path]:
        if os.path.exists(p):
            os.remove(p)

    nan_count = int(np.isnan(final_emb).sum())
    log(f"NaN values: {nan_count}")
    log("Done.")


# ─────────────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────────────
report_dir = os.path.join(TEXT_OUT, "reports")
os.makedirs(report_dir, exist_ok=True)
report_path = os.path.join(report_dir, "encoding_report_hunk_v2.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines) + "\n")
log(f"\nReport saved: {report_path}")
