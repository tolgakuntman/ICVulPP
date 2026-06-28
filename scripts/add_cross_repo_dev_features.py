"""
Add cross-repo developer experience features to developer_experience.csv.

Environment: icvul++
Input:  data_new/graph_ready_sampling_v2/developer_experience.csv
Output: same file (in-place) with two new columns appended:
    - cross_repo_commits_before
    - num_repos_contributed_before

Algorithm (leakage-free, strict <):
For each row (commit_hash, dev_email, role) at author_date T in repo R:
  cross_repo_commits_before:
    Sum over all OTHER repos S of:
      max(repo_total_commits_before) from rows of same dev_email in repo S
      where that row's author_date <= T.
    If no such row exists for repo S before T, contribute 0.
  num_repos_contributed_before:
    Count of distinct repos where dev has ANY row with author_date < T.
    Includes repo R itself if they had earlier commits there (author_date < T).
"""

import csv
import os
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path

# Script-location relative, OS-independent.
DATA_PATH = str(
    Path(__file__).resolve().parents[1] / "DATA_FINAL" / "dev_exp" / "developer_experience.csv"
)


def parse_date(s):
    """Parse ISO 8601 datetime string, returning a UTC-normalised datetime."""
    if not s:
        return None
    # Replace 'T' separator for compatibility
    s = s.strip()
    # Handle both '+HH:MM' and 'Z' suffixes, and naive datetimes
    for fmt in (
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ):
        try:
            dt = datetime.strptime(s, fmt)
            # Normalise to UTC-aware so comparisons work across timezone offsets
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue
    raise ValueError(f"Cannot parse date: {s!r}")


def main():
    print("Loading developer_experience.csv ...")
    rows = []
    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames[:]
        for row in reader:
            rows.append(row)

    total = len(rows)
    print(f"  Loaded {total:,} rows")

    # Pre-parse all author_dates
    print("Parsing author_dates ...")
    dates = []
    for r in rows:
        dates.append(parse_date(r["author_date"]))

    # Build per-developer index:
    #   dev_repo_timeline[email][repo_url] = sorted list of (author_date, repo_total_commits_before)
    print("Building per-developer repo timelines ...")
    dev_repo_timeline = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        email = r["dev_email"]
        repo = r["repo_url"]
        dt = dates[i]
        val = int(r["repo_total_commits_before"]) if r["repo_total_commits_before"] else 0
        dev_repo_timeline[email][repo].append((dt, val))

    # Sort each timeline once
    for email in dev_repo_timeline:
        for repo in dev_repo_timeline[email]:
            dev_repo_timeline[email][repo].sort(key=lambda x: x[0])

    print(f"  Unique developers: {len(dev_repo_timeline):,}")

    # Compute features
    print("Computing cross_repo_commits_before and num_repos_contributed_before ...")

    cross_repo_commits = []
    num_repos_before = []

    for i, r in enumerate(rows):
        email = r["dev_email"]
        this_repo = r["repo_url"]
        T = dates[i]

        dev_repos = dev_repo_timeline[email]  # dict: repo -> sorted [(dt, val)]

        cr_commits = 0
        repos_before = 0

        for repo, timeline in dev_repos.items():
            # For cross_repo: only OTHER repos
            # For num_repos: any repo (including current repo) with date < T
            if repo != this_repo:
                # Find max repo_total_commits_before from rows where author_date <= T
                # (using <= because commits in other repos at the same timestamp are
                # prior context, not the current commit)
                best_val = 0
                for dt, val in timeline:
                    if dt <= T:
                        best_val = max(best_val, val)
                    else:
                        break  # sorted, no need to continue
                cr_commits += best_val

                # Count this other repo if it has any row with date < T (strict)
                for dt, val in timeline:
                    if dt < T:
                        repos_before += 1
                        break
            else:
                # Current repo: count for num_repos if there's an earlier row (strict <)
                for dt, val in timeline:
                    if dt < T:
                        repos_before += 1
                        break

        cross_repo_commits.append(cr_commits)
        num_repos_before.append(repos_before)

        if (i + 1) % 5000 == 0:
            print(f"  Processed {i+1:,}/{total:,} rows ...")

    print("Done computing features.")

    # --- Leakage check ---
    print("\nRunning leakage checks ...")
    # Find each developer's globally earliest commit (across all repos)
    dev_first_date = {}
    for i, r in enumerate(rows):
        email = r["dev_email"]
        T = dates[i]
        if email not in dev_first_date or T < dev_first_date[email]:
            dev_first_date[email] = T

    first_commit_violations_cr = 0
    first_commit_violations_nr = 0
    for i, r in enumerate(rows):
        email = r["dev_email"]
        T = dates[i]
        if T == dev_first_date[email]:
            if cross_repo_commits[i] != 0:
                first_commit_violations_cr += 1
            if num_repos_before[i] != 0:
                first_commit_violations_nr += 1

    print(f"  First-ever commit rows with cross_repo_commits_before != 0: {first_commit_violations_cr}")
    print(f"  First-ever commit rows with num_repos_contributed_before != 0: {first_commit_violations_nr}")
    if first_commit_violations_cr == 0 and first_commit_violations_nr == 0:
        print("  PASS: No leakage detected on first commits.")
    else:
        print("  WARN: Leakage detected — investigate before writing output.")

    # --- Statistics ---
    print("\nFeature statistics:")
    import statistics

    def stats(name, vals):
        n = len(vals)
        zeros = sum(1 for v in vals if v == 0)
        mn = min(vals)
        mx = max(vals)
        mean = sum(vals) / n
        med = statistics.median(vals)
        p95 = sorted(vals)[int(0.95 * n)]
        p99 = sorted(vals)[int(0.99 * n)]
        print(f"  {name}:")
        print(f"    min={mn}, max={mx}, mean={mean:.2f}, median={med:.1f}, p95={p95}, p99={p99}")
        print(f"    % zeros: {100*zeros/n:.1f}%  ({zeros:,}/{n:,})")

    stats("cross_repo_commits_before", cross_repo_commits)
    stats("num_repos_contributed_before", num_repos_before)

    # Distribution of num_repos_contributed_before
    from collections import Counter
    nr_dist = Counter(num_repos_before)
    print("\n  num_repos_contributed_before distribution (top 10):")
    for k, cnt in sorted(nr_dist.items())[:10]:
        print(f"    {k} repos: {cnt:,} rows ({100*cnt/total:.1f}%)")

    # --- Write output ---
    print(f"\nWriting updated file to {DATA_PATH} ...")
    new_fieldnames = fieldnames + ["cross_repo_commits_before", "num_repos_contributed_before"]

    tmp_path = DATA_PATH + ".tmp"
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=new_fieldnames)
        writer.writeheader()
        for i, r in enumerate(rows):
            r["cross_repo_commits_before"] = cross_repo_commits[i]
            r["num_repos_contributed_before"] = num_repos_before[i]
            writer.writerow(r)

    # Atomic replace
    os.replace(tmp_path, DATA_PATH)
    print("Done. File updated in place.")

    # Verify
    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        first = next(reader)
    assert "cross_repo_commits_before" in first, "Column missing after write!"
    assert "num_repos_contributed_before" in first, "Column missing after write!"
    print("Verification PASS: both new columns present in written file.")


if __name__ == "__main__":
    main()
