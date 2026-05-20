"""
validate_gcb_100.py
Validates 100 randomly sampled GraphCodeBERT function code embeddings by
re-encoding from source and comparing cosine similarity with stored embeddings.
"""

import warnings
warnings.filterwarnings("ignore")

import os
import sys
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
import logging

# Suppress transformers warnings
logging.getLogger("transformers").setLevel(logging.ERROR)

# ── Paths ────────────────────────────────────────────────────────────────────
from pathlib import Path
BASE = Path(__file__).resolve().parents[2]
EMB_PATH   = str(BASE / "graph_ready_sampling_v2" / "encodings" / "code" / "function_code_embeddings.npy")
IDX_PATH   = str(BASE / "graph_ready_sampling_v2" / "encodings" / "code" / "function_code_index.csv")
FUNC_PATH  = str(BASE / "data_new" / "graph_ready_sampling_v2" / "function_info.csv")
MODEL_NAME = "microsoft/graphcodebert-base"

# ── 1. Load embeddings + index ────────────────────────────────────────────────
print("Loading embeddings and index...")
embeddings = np.load(EMB_PATH)          # (N, 768) float32
index_df   = pd.read_csv(IDX_PATH)      # columns: hash, name, filename
assert len(embeddings) == len(index_df), (
    f"Mismatch: {len(embeddings)} embeddings vs {len(index_df)} index rows"
)
print(f"  Embeddings shape: {embeddings.shape}")
print(f"  Index rows:       {len(index_df)}")

# ── 2. Load function_info (code source) ───────────────────────────────────────
print("Loading function_info_v4_merged.csv (code column)...")
func_df = pd.read_csv(
    FUNC_PATH,
    usecols=["hash", "name", "filename", "code"],
    low_memory=False,
)
func_df = func_df.dropna(subset=["code"])
print(f"  Rows after dropping null code: {len(func_df)}")

# Build a lookup dict: (hash, name, filename) -> code
func_lookup = {}
for row in func_df.itertuples(index=False):
    key = (row.hash, row.name, row.filename)
    func_lookup[key] = row.code

# ── 3. Load model & tokenizer ─────────────────────────────────────────────────
print(f"Loading model: {MODEL_NAME} ...")
torch.set_num_threads(8)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Suppress UNEXPECTED/MISSING key warnings from the model load
import transformers.modeling_utils as _mu
_orig_load = _mu.PreTrainedModel._load_state_dict_into_model if hasattr(_mu.PreTrainedModel, '_load_state_dict_into_model') else None

model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()
print("  Model loaded.")

# ── 4. Sample 100 positions ───────────────────────────────────────────────────
np.random.seed(42)
N = len(index_df)
sample_positions = np.random.choice(N, size=min(100, N), replace=False)
print(f"\nSampling {len(sample_positions)} positions from {N} total embeddings...\n")

# ── 5. Re-encode and compare ──────────────────────────────────────────────────
def encode_code(code_str: str) -> np.ndarray:
    """Encode a code string with GraphCodeBERT, return L2-normalised CLS vector."""
    # Pre-truncate to 8000 chars to avoid huge tokenizer overhead
    text = code_str[:8000]
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=False,
    )
    with torch.no_grad():
        outputs = model(**inputs)
    cls = outputs.last_hidden_state[:, 0, :].squeeze(0).numpy()  # (768,)
    norm = np.linalg.norm(cls)
    if norm > 0:
        cls = cls / norm
    return cls.astype(np.float32)


similarities = []
failures = []  # (position, func_name, sim)
skipped = 0

for pos in sample_positions:
    row = index_df.iloc[pos]
    key = (row["hash"], row["name"], row["filename"])

    # Look up code
    code = func_lookup.get(key)
    if code is None:
        print(f"  [SKIP] pos={pos}  key not found in function_info: {key}")
        skipped += 1
        continue

    # Stored embedding (already L2-normalised at encoding time)
    stored = embeddings[pos].astype(np.float64)
    stored_norm = np.linalg.norm(stored)
    if stored_norm > 0:
        stored = stored / stored_norm  # ensure unit norm for cosine

    # Re-encode
    try:
        reenc = encode_code(code).astype(np.float64)
    except Exception as e:
        print(f"  [ERROR] pos={pos}  {key[1]}: {e}")
        skipped += 1
        continue

    sim = float(np.dot(stored, reenc))
    similarities.append(sim)

    if sim < 0.99:
        failures.append((pos, row["name"], sim))

# ── 6. Report ─────────────────────────────────────────────────────────────────
sims = np.array(similarities)
print("=" * 60)
print("COSINE SIMILARITY REPORT (stored vs re-encoded)")
print("=" * 60)
print(f"  Samples evaluated : {len(sims)}  (skipped: {skipped})")
print(f"  Min               : {sims.min():.6f}")
print(f"  Max               : {sims.max():.6f}")
print(f"  Mean              : {sims.mean():.6f}")
print(f"  Std               : {sims.std():.6f}")
print()
print(f"  sim > 0.999       : {(sims > 0.999).sum()}")
print(f"  sim > 0.99        : {(sims > 0.99).sum()}")
print(f"  sim < 0.99        : {(sims < 0.99).sum()}")

if failures:
    print("\nFAILURES (sim < 0.99):")
    for pos, fname, sim in failures:
        print(f"  pos={pos:6d}  name={fname!r:40s}  sim={sim:.6f}")

# ── 7. PASS/FAIL summary ──────────────────────────────────────────────────────
print()
print("=" * 60)
n_fail = len(failures)
n_ok   = len(sims) - n_fail
if n_fail == 0:
    print(f"PASS — all {len(sims)} sampled embeddings reproduced with sim >= 0.99")
else:
    pct = 100 * n_fail / len(sims)
    print(f"FAIL — {n_fail}/{len(sims)} ({pct:.1f}%) embeddings below 0.99 similarity")
print("=" * 60)
