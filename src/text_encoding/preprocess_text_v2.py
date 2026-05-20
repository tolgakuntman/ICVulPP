"""
Preprocess text columns for sentence transformer encoding — graph_ready_sampling_v2.

Inputs:
  graph_ready_sampling_v2/function_info.csv        → function signature
  data_new/repository_info.csv                     → repo description + topics (reused)

NOTE: commit messages are intentionally excluded — they are label-leaking.
FC commit messages contain "fix", "CVE-XXXX" etc. at 36-16% higher rates than
VCC messages. Encoding them would let the model shortcut on message language
rather than learning code semantics.

Outputs (all in graph_ready_sampling_v2/encodings/text/processed/):
  function_signature_clean.csv
  repo_description_clean.csv
  repo_topics_clean.csv
"""

import ast
import os
import sys
import pandas as pd

if sys.stdout.encoding != "utf-8":
    sys.stdout = open(sys.stdout.fileno(), mode="w", encoding="utf-8", buffering=1)

ROOT    = os.path.join(os.path.dirname(__file__), "..", "..")
V2_DATA = os.path.join(ROOT, "data_new", "graph_ready_sampling_v2")  # shipped data files
V2_OUT  = os.path.join(ROOT, "graph_ready_sampling_v2")              # encoding/feature artifacts
OUT     = os.path.join(V2_OUT, "encodings", "text", "processed")
DATA    = os.path.join(ROOT, "data_new")
os.makedirs(OUT, exist_ok=True)

report_lines = []

def log(msg):
    print(msg, flush=True)
    report_lines.append(msg)


# ── 1. Function signatures ───────────────────────────────────────────────────
log("")
log("=" * 60)
log("1. function_info.csv  →  signature  (chunked, deduped)")
log("=" * 60)

FN_CSV = os.path.join(V2_DATA, "function_info.csv")
CHUNK_SIZE = 500_000
seen_sigs = set()
sig_rows = []

chunk_num = 0
for chunk in pd.read_csv(FN_CSV, usecols=["hash", "signature"], chunksize=CHUNK_SIZE):
    chunk_num += 1
    chunk = chunk.dropna(subset=["signature"])
    chunk = chunk[chunk["signature"].str.strip() != ""]
    sig_rows.append(chunk)
    if chunk_num % 10 == 0:
        log(f"  Read {chunk_num * CHUNK_SIZE:,} rows ...")

funcs = pd.concat(sig_rows, ignore_index=True)
log(f"  Total non-null rows : {len(funcs)}")

# Deduplicate by (hash, signature) to avoid encoding identical strings multiple times
funcs = funcs.drop_duplicates(subset=["hash", "signature"]).reset_index(drop=True)
funcs["row_idx"] = funcs.index
log(f"  After dedup         : {len(funcs)}")

funcs["text"] = funcs["signature"].str.strip()
long_mask = funcs["text"].str.len() > 512
log(f"  Long (>512 chars)   : {long_mask.sum()}  (truncated by tokenizer)")

out = funcs[["hash", "row_idx", "text"]]
out.to_csv(os.path.join(OUT, "function_signature_clean.csv"), index=False)
log(f"  Saved rows          : {len(out)}")


# ── 2. Repository description ────────────────────────────────────────────────
log("")
log("=" * 60)
log("2. data_new/repository_info.csv  →  description  (reused)")
log("=" * 60)

repo_info_path = os.path.join(DATA, "repository_info.csv")
if os.path.exists(repo_info_path):
    repos = pd.read_csv(repo_info_path, usecols=["repo_url", "description"])
    log(f"  Total rows       : {len(repos)}")
    null_mask = repos["description"].isna() | (repos["description"].str.strip() == "")
    log(f"  Null/empty       : {null_mask.sum()}")
    repos = repos[~null_mask].copy()
    repos["text"] = repos["description"].str.strip()
    repos[["repo_url", "text"]].to_csv(os.path.join(OUT, "repo_description_clean.csv"), index=False)
    log(f"  Saved rows       : {len(repos)}")
else:
    log("  SKIPPED — repository_info.csv not found")


# ── 3. Repository topics ─────────────────────────────────────────────────────
log("")
log("=" * 60)
log("3. data_new/repository_info.csv  →  topics  (reused)")
log("=" * 60)

if os.path.exists(repo_info_path):
    repos_t = pd.read_csv(repo_info_path, usecols=["repo_url", "topics"])
    log(f"  Total rows       : {len(repos_t)}")

    def parse_topics(val):
        if pd.isna(val):
            return None
        try:
            lst = ast.literal_eval(val)
            if isinstance(lst, list) and len(lst) > 0:
                return ", ".join(str(t) for t in lst)
        except Exception:
            pass
        return None

    repos_t["text"] = repos_t["topics"].apply(parse_topics)
    empty_mask = repos_t["text"].isna()
    log(f"  Empty/unparseable: {empty_mask.sum()}")
    repos_t = repos_t[~empty_mask].copy()
    repos_t[["repo_url", "text"]].to_csv(os.path.join(OUT, "repo_topics_clean.csv"), index=False)
    log(f"  Saved rows       : {len(repos_t)}")
else:
    log("  SKIPPED — repository_info.csv not found")


# ── Report ───────────────────────────────────────────────────────────────────
report_dir = os.path.join(V2_OUT, "encodings", "text", "reports")
os.makedirs(report_dir, exist_ok=True)
report_path = os.path.join(report_dir, "preprocessing_report_v2.txt")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines) + "\n")

log("")
log(f"Report saved: {report_path}")
