"""
Encode preprocessed text columns with all-mpnet-base-v2 — graph_ready_sampling_v2.

Reads clean CSVs from graph_ready_sampling_v2/encodings/text/processed/,
saves .npy embeddings + index CSVs to graph_ready_sampling_v2/encodings/text/.

NOTE: commit messages are intentionally excluded — they are label-leaking.
FC messages contain "fix"/"CVE-XXXX" at significantly higher rates than VCC messages.

Outputs:
  function_signature_embeddings.npy      + function_signature_index.csv
  repo_description_embeddings.npy        + repo_description_index.csv   (if available)
  repo_topics_embeddings.npy             + repo_topics_index.csv        (if available)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

if sys.stdout.encoding != "utf-8":
    sys.stdout = open(sys.stdout.fileno(), mode="w", encoding="utf-8", buffering=1)

ROOT   = os.path.join(os.path.dirname(__file__), "..", "..")
V2_OUT = os.path.join(ROOT, "graph_ready_sampling_v2")               # encoding artifacts (this script writes only)
PROC   = os.path.join(V2_OUT, "encodings", "text", "processed")
OUT    = os.path.join(V2_OUT, "encodings", "text")
os.makedirs(OUT, exist_ok=True)

MODEL_NAME = "all-mpnet-base-v2"
BATCH_SIZE = 256

report_lines = []

def log(msg):
    print(msg, flush=True)
    report_lines.append(msg)


def encode_column(stem, id_cols, text_col="text", batch_size=BATCH_SIZE):
    src = os.path.join(PROC, f"{stem}_clean.csv")
    if not os.path.exists(src):
        log(f"\n  SKIPPED {stem} — clean CSV not found: {src}")
        return None

    emb_path = os.path.join(OUT, f"{stem}_embeddings.npy")
    idx_path  = os.path.join(OUT, f"{stem}_index.csv")

    log(f"\n{'='*60}")
    log(f"Encoding: {stem}")
    if os.path.exists(emb_path) and os.path.exists(idx_path):
        embeddings = np.load(emb_path)
        log(f"  SKIPPED (already exists)  shape {embeddings.shape}")
        return embeddings.shape

    df    = pd.read_csv(src)
    texts = df[text_col].fillna("").tolist()
    log(f"  Rows: {len(texts)}")
    t0 = time.time()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    ).astype("float32")

    elapsed = time.time() - t0
    log(f"  Done in {elapsed:.1f}s  →  shape {embeddings.shape}")

    np.save(emb_path, embeddings)
    log(f"  Saved: {emb_path}")

    flag_cols = [c for c in df.columns if c.startswith("msg_")]
    keep_cols = id_cols + flag_cols
    index_df  = df[keep_cols].reset_index(drop=True)
    index_df.to_csv(idx_path, index=False)
    log(f"  Saved: {idx_path}")

    assert len(embeddings) == len(index_df), "Embedding/index length mismatch!"
    nan_count = int(np.isnan(embeddings).sum())
    log(f"  NaN values: {nan_count}")

    return embeddings.shape


# ── Load model ───────────────────────────────────────────────────────────────
log(f"Loading model: {MODEL_NAME}")
t0 = time.time()
model = SentenceTransformer(MODEL_NAME)
log(f"Model loaded in {time.time()-t0:.1f}s")
log(f"Embedding dim: {model.get_sentence_embedding_dimension()}")

# ── Encode ───────────────────────────────────────────────────────────────────
shapes = {}
shapes["function_signature"]   = encode_column("function_signature",   id_cols=["hash", "row_idx"], batch_size=512)
shapes["repo_description"]     = encode_column("repo_description",     id_cols=["repo_url"])
shapes["repo_topics"]          = encode_column("repo_topics",          id_cols=["repo_url"])

# ── Summary ──────────────────────────────────────────────────────────────────
log("\n" + "=" * 60)
log("SUMMARY")
log("=" * 60)
for k, shape in shapes.items():
    log(f"  {k:<35} {str(shape)}")

report_dir = os.path.join(V2_OUT, "encodings", "text", "reports")
os.makedirs(report_dir, exist_ok=True)
report_path = os.path.join(report_dir, "encoding_report_v2.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines) + "\n")
log(f"\nReport saved: {report_path}")
