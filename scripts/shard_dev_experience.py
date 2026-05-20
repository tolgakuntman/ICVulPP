"""
shard_dev_experience.py — Shard the commit list for parallel developer experience extraction.

Environment: conda activate icvulpp

Reads: data_new/graph_ready_sampling_v2/commit_info.csv
Writes: data_new/dev_experience_shards/shard_00_commits.csv ... shard_19_commits.csv

Strategy: weighted bin-packing (greedy largest-first).
  - Repos are never split across shards (we need the full repo log in one place).
  - Weight = max(num_commits_in_dataset, 100) as a floor for clone+log overhead.
  - 20 shards targeting roughly equal total weight.

Usage:
    python scripts/shard_dev_experience.py
"""

import collections
import csv
import os
import sys

csv.field_size_limit(sys.maxsize)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

COMMIT_INFO = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data_new",
    "graph_ready_sampling_v2",
    "commit_info.csv",
)
OUTPUT_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",
    "data_new",
    "dev_experience_shards",
)
N_SHARDS = 20
WEIGHT_FLOOR = 100  # minimum weight per repo to account for clone+log overhead


# ---------------------------------------------------------------------------
# Load commit_info
# ---------------------------------------------------------------------------

def load_commits(path: str) -> tuple[list[dict], dict[str, list[dict]]]:
    """Return (all_rows, repo_url -> [rows])."""
    all_rows: list[dict] = []
    repo_map: dict[str, list[dict]] = collections.defaultdict(list)

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            all_rows.append(row)
            repo_map[row["repo_url"].strip()].append(row)

    return all_rows, repo_map


# ---------------------------------------------------------------------------
# Weighted bin-packing (greedy largest-first)
# ---------------------------------------------------------------------------

def pack_repos(
    repo_map: dict[str, list[dict]],
    n_shards: int,
    weight_floor: int,
) -> list[list[str]]:
    """Assign repos to shards. Returns list[shard] where each shard is a list of repo_urls."""
    # (weight, repo_url, commits)
    items = []
    for url, rows in repo_map.items():
        w = max(len(rows), weight_floor)
        items.append((w, url))

    # Sort descending by weight
    items.sort(key=lambda x: -x[0])

    shard_weights = [0] * n_shards
    shard_repos: list[list[str]] = [[] for _ in range(n_shards)]

    for weight, url in items:
        # Greedy: place into lightest shard
        lightest = min(range(n_shards), key=lambda i: shard_weights[i])
        shard_weights[lightest] += weight
        shard_repos[lightest].append(url)

    return shard_repos, shard_weights


# ---------------------------------------------------------------------------
# Write shard files
# ---------------------------------------------------------------------------

def write_shards(
    shard_repos: list[list[str]],
    repo_map: dict[str, list[dict]],
    output_dir: str,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    for shard_id, repo_urls in enumerate(shard_repos):
        out_path = os.path.join(output_dir, f"shard_{shard_id:02d}_commits.csv")
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["hash", "repo_url"])
            for url in repo_urls:
                for row in repo_map[url]:
                    writer.writerow([row["hash"], url])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    commit_info_path = os.path.abspath(COMMIT_INFO)
    output_dir = os.path.abspath(OUTPUT_DIR)

    print(f"Reading: {commit_info_path}", flush=True)
    all_rows, repo_map = load_commits(commit_info_path)
    print(f"  Total commits : {len(all_rows)}", flush=True)
    print(f"  Total repos   : {len(repo_map)}", flush=True)

    shard_repos, shard_weights = pack_repos(repo_map, N_SHARDS, WEIGHT_FLOOR)

    print(f"\nWriting {N_SHARDS} shards to: {output_dir}", flush=True)
    write_shards(shard_repos, repo_map, output_dir)

    # Print summary table
    print("\nShard summary (id | repos | commits | weight):")
    print("-" * 52)
    for i, (repos, w) in enumerate(zip(shard_repos, shard_weights)):
        n_commits = sum(len(repo_map[u]) for u in repos)
        print(f"  shard_{i:02d}  {len(repos):4d} repos  {n_commits:6d} commits  weight={w:6d}")

    total_commits = sum(len(v) for v in repo_map.values())
    print("-" * 52)
    print(f"  TOTAL     {len(repo_map):4d} repos  {total_commits:6d} commits")
    print(f"\nMin shard weight: {min(shard_weights)}")
    print(f"Max shard weight: {max(shard_weights)}")
    print(f"Imbalance ratio : {max(shard_weights) / (min(shard_weights) or 1):.2f}x")
    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
