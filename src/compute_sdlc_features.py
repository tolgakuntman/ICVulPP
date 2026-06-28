#!/usr/bin/env python3
"""
compute_sdlc_features.py

Recomputes ALL SDLC feature CSVs from the v4 filtered SDLC tables.

Inputs:
  data/sdlc_filtered/pull_request_info_v4.csv
  data/sdlc_filtered/issue_info_v4.csv
  data/sdlc_filtered/release_tag_info_v4.csv
  data/processed/commit_info.csv
  data/processed/cve_fc_vcc_mapping.csv

Outputs:
  data/sdlc_features/commit_pr_features.csv
  data/sdlc_features/commit_issue_features.csv
  data/sdlc_features/commit_tag_features.csv
  data/sdlc_features/commit_level_base6_features.csv
  data/sdlc_features/final_commit_level_features.csv

Feature definitions (per commit, anchor = commit datetime):
──────────────────────────────────────────────────────────────────────────────
has_sdlc_data         1 if the commit's repo has ANY GitHub PR/issue data in
                      the filtered tables, 0 for email-workflow repos (Linux,
                      OpenBSD, radare2, SQLite, etc.) — use for GNN masking.

pr_count_30d          PRs open at anchor where PR was created ≤ 30d before anchor
pr_count_90d          PRs open at anchor where PR was created ≤ 90d before anchor
pr_count_180d         PRs open at anchor where PR was created ≤ 180d before anchor
                      (open at anchor = created_at ≤ anchor AND
                       (state='open' OR closed_at > anchor))
pr_age_median         Median(anchor − created_at) in days for open PRs (180d set)
pr_merge_or_close_rate_180d
                      PRs closed in [anchor−180d, anchor] /
                      max(PRs created in [anchor−180d, anchor+180d], 1)  [0,1]
pr_to_issue_open_ratio_90d
                      PRs active in [anchor−90d, anchor] /
                      max(issues active in [anchor−90d, anchor], 1)

issue_open_30d        Issues open at anchor (created ≤ 30d before anchor)
issue_open_90d        Issues open at anchor (created ≤ 90d before anchor)
issue_open_180d       Issues open at anchor (created ≤ 180d before anchor)
issue_age_median      Median(anchor − created_at) for open issues (180d set)
issue_close_rate_180d Issues closed in [anchor−180d, anchor] /
                      max(issues created in [anchor−180d, anchor+180d], 1)  [0,1]

prev_tag_name         Name of the release tag immediately before anchor
                      (NaN if none found within TAG_WINDOW_PRE=365d before)
prev_tag_dt           Datetime of that release
next_tag_name         Name of the release tag immediately after anchor
                      (NaN if none found within TAG_WINDOW_POST=365d after)
next_tag_dt           Datetime of that release
days_since_prev_tag   Days from prev_tag_dt to anchor (NaN if no prev tag)
days_to_next_tag      Days from anchor to next_tag_dt (NaN if no next tag)
release_cycle_position
                      days_since_prev_tag / (days_since_prev_tag + days_to_next_tag)
                      ∈ [0,1] — position within the enclosing release cycle.
                      NaN if either prev or next tag is missing.
has_prev_tag          1 if a prev tag was found
has_next_tag          1 if a next tag was found
tags_last_180d        Tags with created_at in [anchor−180d, anchor]

activity_since_last_tag
                      (PRs + issues created in [prev_tag_dt, anchor]) / days × 30
                      Falls back to [anchor−180d, anchor] if no prev tag.
has_issue_pr_gap      1 if issue_open_180d > 0 AND pr_count_180d == 0

Usage:
    cd /path/to/ICVul++
    python src/compute_sdlc_features.py
"""

import ast
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE     = Path(__file__).parent.parent
DATA     = BASE / "DATA_FINAL"
PROC     = DATA / "processed"
FILT     = DATA / "sdlc_filtered"
FEAT     = DATA / "sdlc_features"
FEAT.mkdir(parents=True, exist_ok=True)

CI_CSV   = PROC / "commit_info.csv"
CVE_CSV  = PROC / "cve_fc_vcc_mapping.csv"
PR_FILT  = FILT / "pull_request_info_v4.csv"
ISS_FILT = FILT / "issue_info_v4.csv"
TAG_FILT = FILT / "release_tag_info_v4.csv"

PR_FEAT  = FEAT / "commit_pr_features.csv"
ISS_FEAT = FEAT / "commit_issue_features.csv"
TAG_FEAT = FEAT / "commit_tag_features.csv"
BASE6    = FEAT / "commit_level_base6_features.csv"
FINAL    = FEAT / "final_commit_level_features.csv"

SCALES = [30, 90, 180]  # days for multi-scale PR / issue open-at-anchor counts


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _expand_vcc(val):
    if pd.isna(val) or val is None:
        return []
    s = str(val).strip()
    if s in ('', '[]', 'nan'):
        return []
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list):
            return [str(h).strip() for h in parsed if len(str(h).strip()) == 40]
        c = str(parsed).strip()
        return [c] if len(c) == 40 else []
    except Exception:
        return [s] if len(s) == 40 else []


def _parse_single(val):
    if pd.isna(val) or val is None:
        return None
    s = str(val).strip()
    if s in ('', '[]', 'nan'):
        return None
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list):
            return str(parsed[0]).strip() if parsed else None
        return str(parsed).strip()
    except Exception:
        return s if len(s) == 40 else None


def load_commits() -> pd.DataFrame:
    """Load commit_info, parse anchor datetime, add y_binary / repo_url from CVE mapping."""
    ci = pd.read_csv(CI_CSV)
    date_col = "committer_date" if "committer_date" in ci.columns else "author_date"
    ci["anchor_dt"]      = pd.to_datetime(ci[date_col], utc=True, errors="coerce")
    ci["author_date_raw"] = ci[date_col]

    cve = pd.read_csv(CVE_CSV)
    label_rows = []
    for _, r in cve.iterrows():
        cwe  = r.get("cwe_id", None)
        repo = r.get("repo_url", None)
        fc   = _parse_single(r.get("fc_hash"))
        if fc:
            label_rows.append({"hash": fc, "y_binary": 0,
                                "cwe_id": cwe, "cve_repo_url": repo})
        for vcc in _expand_vcc(r.get("vcc_hash")):
            label_rows.append({"hash": vcc, "y_binary": 1,
                                "cwe_id": cwe, "cve_repo_url": repo})

    labels = pd.DataFrame(label_rows).drop_duplicates(subset=["hash"])
    ci = ci.merge(labels, on="hash", how="left")
    ci["y_binary"] = ci["y_binary"].fillna(0).astype(int)

    if "commit_type" not in ci.columns:
        ci["commit_type"] = ci["y_binary"].map({1: "VCC", 0: "FC"})

    if "repo_url" not in ci.columns:
        ci["repo_url"] = ci["cve_repo_url"]
    else:
        ci["repo_url"] = ci["repo_url"].fillna(ci.get("cve_repo_url", pd.NA))

    # Deduplicate: keep VCC row when a hash appears as both FC and VCC
    ci = ci.sort_values("y_binary", ascending=False).drop_duplicates(subset=["hash"])
    return ci


def _long_form(df: pd.DataFrame,
               hash_cols=("fc_hash", "vcc_hash")) -> pd.DataFrame:
    """Expand filtered table to one row per commit_hash."""
    parts = []
    for col in hash_cols:
        sub = df[df[col].notna()].copy()
        sub["commit_hash"] = sub[col]
        parts.append(sub)
    return pd.concat(parts, ignore_index=True).drop_duplicates()


# ---------------------------------------------------------------------------
# PR features (multi-scale)
# ---------------------------------------------------------------------------

def compute_pr_features(ci: pd.DataFrame,
                        pr_filt: pd.DataFrame) -> pd.DataFrame:
    """
    Returns DataFrame keyed by hash with columns:
      pr_count_{30,90,180}d, pr_age_median,
      pr_merge_or_close_rate_180d, pr_90d_count (for ratio)
    """
    prs = pr_filt.copy()
    prs["created_dt"] = pd.to_datetime(prs["created_at"], utc=True, errors="coerce")
    prs["closed_dt"]  = pd.to_datetime(prs["closed_at"],  utc=True, errors="coerce")

    prs_long = _long_form(prs)
    prs_long = prs_long.merge(
        ci[["hash", "anchor_dt"]].rename(columns={"hash": "commit_hash"}),
        on="commit_hash", how="inner"
    )

    anc = prs_long["anchor_dt"]

    # All PRs open at anchor (from the full 180d pool)
    open_mask = (
        (prs_long["created_dt"] <= anc) &
        (prs_long["closed_dt"].isna() | (prs_long["closed_dt"] > anc))
    )
    open_prs = prs_long[open_mask].copy()
    open_prs["age_days"] = (
        (anc[open_mask] - open_prs["created_dt"]).dt.total_seconds() / 86400
    )

    pr_age_med = open_prs.groupby("commit_hash")["age_days"].median().rename("pr_age_median")

    # Multi-scale open counts
    scale_counts = {}
    for W in SCALES:
        w_mask = open_mask & (prs_long["created_dt"] >= anc - pd.Timedelta(days=W))
        scale_counts[f"pr_count_{W}d"] = (
            prs_long[w_mask].groupby("commit_hash").size().rename(f"pr_count_{W}d")
        )

    # pr_merge_or_close_rate_180d
    since_180 = anc - pd.Timedelta(days=180)
    until_180 = anc + pd.Timedelta(days=180)
    total_180  = prs_long[
        (prs_long["created_dt"] >= since_180) & (prs_long["created_dt"] <= until_180)
    ].groupby("commit_hash").size()
    closed_180 = prs_long[
        (prs_long["closed_dt"] >= since_180) & (prs_long["closed_dt"] <= anc)
    ].groupby("commit_hash").size()
    pr_close_rate = (closed_180 / total_180.clip(lower=1)).clip(upper=1.0)
    pr_close_rate.name = "pr_merge_or_close_rate_180d"

    # 90-day PR count for ratio feature
    since_90 = anc - pd.Timedelta(days=90)
    pr_90 = prs_long[
        ((prs_long["created_dt"] >= since_90) & (prs_long["created_dt"] <= anc)) |
        ((prs_long["closed_dt"]  >= since_90) & (prs_long["closed_dt"]  <= anc))
    ].groupby("commit_hash").size().rename("pr_90d_count")

    # Assemble
    result = ci[["hash"]].copy()
    for name, series in scale_counts.items():
        result = result.merge(
            series.reset_index().rename(columns={"commit_hash": "hash"}),
            on="hash", how="left"
        )
    result = (result
              .merge(pr_age_med.reset_index().rename(columns={"commit_hash": "hash"}),
                     on="hash", how="left")
              .merge(pr_close_rate.reset_index().rename(columns={"commit_hash": "hash"}),
                     on="hash", how="left")
              .merge(pr_90.reset_index().rename(columns={"commit_hash": "hash"}),
                     on="hash", how="left"))

    fill_cols = ([f"pr_count_{W}d" for W in SCALES] +
                 ["pr_age_median", "pr_merge_or_close_rate_180d", "pr_90d_count"])
    result[fill_cols] = result[fill_cols].fillna(0.0)
    return result


# ---------------------------------------------------------------------------
# Issue features (multi-scale)
# ---------------------------------------------------------------------------

def compute_issue_features(ci: pd.DataFrame,
                           iss_filt: pd.DataFrame) -> pd.DataFrame:
    """
    Returns DataFrame keyed by hash with columns:
      issue_open_{30,90,180}d, issue_age_median,
      issue_close_rate_180d, iss_90d_count (for ratio)
    """
    iss = iss_filt.copy()
    iss["created_dt"] = pd.to_datetime(iss["created_at"], utc=True, errors="coerce")
    iss["closed_dt"]  = pd.to_datetime(iss["closed_at"],  utc=True, errors="coerce")

    iss_long = _long_form(iss)
    iss_long = iss_long.merge(
        ci[["hash", "anchor_dt"]].rename(columns={"hash": "commit_hash"}),
        on="commit_hash", how="inner"
    )

    anc = iss_long["anchor_dt"]

    open_mask = (
        (iss_long["created_dt"] <= anc) &
        (iss_long["closed_dt"].isna() | (iss_long["closed_dt"] > anc))
    )
    open_iss = iss_long[open_mask].copy()
    open_iss["age_days"] = (
        (anc[open_mask] - open_iss["created_dt"]).dt.total_seconds() / 86400
    )

    iss_age_med = open_iss.groupby("commit_hash")["age_days"].median().rename("issue_age_median")

    scale_counts = {}
    for W in SCALES:
        w_mask = open_mask & (iss_long["created_dt"] >= anc - pd.Timedelta(days=W))
        scale_counts[f"issue_open_{W}d"] = (
            iss_long[w_mask].groupby("commit_hash").size().rename(f"issue_open_{W}d")
        )

    # issue_close_rate_180d
    since_180 = anc - pd.Timedelta(days=180)
    until_180 = anc + pd.Timedelta(days=180)
    total_180 = iss_long[
        (iss_long["created_dt"] >= since_180) & (iss_long["created_dt"] <= until_180)
    ].groupby("commit_hash").size()
    closed_180 = iss_long[
        (iss_long["closed_dt"] >= since_180) & (iss_long["closed_dt"] <= anc)
    ].groupby("commit_hash").size()
    iss_close_rate = (closed_180 / total_180.clip(lower=1)).clip(upper=1.0)
    iss_close_rate.name = "issue_close_rate_180d"

    # 90-day issue count for ratio
    since_90 = anc - pd.Timedelta(days=90)
    iss_90 = iss_long[
        ((iss_long["created_dt"] >= since_90) & (iss_long["created_dt"] <= anc)) |
        ((iss_long["closed_dt"]  >= since_90) & (iss_long["closed_dt"]  <= anc))
    ].groupby("commit_hash").size().rename("iss_90d_count")

    result = ci[["hash"]].copy()
    for name, series in scale_counts.items():
        result = result.merge(
            series.reset_index().rename(columns={"commit_hash": "hash"}),
            on="hash", how="left"
        )
    result = (result
              .merge(iss_age_med.reset_index().rename(columns={"commit_hash": "hash"}),
                     on="hash", how="left")
              .merge(iss_close_rate.reset_index().rename(columns={"commit_hash": "hash"}),
                     on="hash", how="left")
              .merge(iss_90.reset_index().rename(columns={"commit_hash": "hash"}),
                     on="hash", how="left"))

    fill_cols = ([f"issue_open_{W}d" for W in SCALES] +
                 ["issue_age_median", "issue_close_rate_180d", "iss_90d_count"])
    result[fill_cols] = result[fill_cols].fillna(0.0)
    return result


# ---------------------------------------------------------------------------
# Tag features  (prev/next/position)
# ---------------------------------------------------------------------------

def compute_tag_features(ci: pd.DataFrame,
                         tag_filt: pd.DataFrame) -> pd.DataFrame:
    """
    Returns DataFrame keyed by hash with columns:
      prev_tag_name        tag name of the release immediately before anchor
      prev_tag_dt          datetime of that release (kept for activity computation)
      next_tag_name        tag name of the release immediately after anchor
      next_tag_dt          datetime of that release
      days_since_prev_tag  (NaN if no prev tag found within TAG_WINDOW_PRE)
      days_to_next_tag     (NaN if no next tag found within TAG_WINDOW_POST)
      release_cycle_position  (NaN if either is missing)
      has_prev_tag, has_next_tag  (binary)
      tags_last_180d
    """
    tags = tag_filt.copy()
    tags["event_dt"] = pd.to_datetime(tags["created_at"], utc=True, errors="coerce")
    tags = tags[tags["event_dt"].notna()].copy()

    tags_long = _long_form(tags)
    tags_long = tags_long.merge(
        ci[["hash", "anchor_dt"]].rename(columns={"hash": "commit_hash"}),
        on="commit_hash", how="inner"
    )

    anc = tags_long["anchor_dt"]

    # Prev tag: most recent tag before (or at) anchor — sort desc, take first per commit
    tags_before = tags_long[tags_long["event_dt"] <= anc].copy()
    prev_info = (tags_before.sort_values("event_dt", ascending=False)
                 .groupby("commit_hash")[["event_dt", "tag_name"]]
                 .first()
                 .rename(columns={"event_dt": "prev_tag_dt", "tag_name": "prev_tag_name"}))

    # Next tag: first tag strictly after anchor — sort asc, take first per commit
    tags_after = tags_long[tags_long["event_dt"] > anc].copy()
    next_info = (tags_after.sort_values("event_dt", ascending=True)
                 .groupby("commit_hash")[["event_dt", "tag_name"]]
                 .first()
                 .rename(columns={"event_dt": "next_tag_dt", "tag_name": "next_tag_name"}))

    # tags_last_180d
    since_180 = anc - pd.Timedelta(days=180)
    n_tags_180 = tags_long[
        (tags_long["event_dt"] >= since_180) & (tags_long["event_dt"] <= anc)
    ].groupby("commit_hash").size().rename("tags_last_180d")

    # Assemble
    result = (ci[["hash", "anchor_dt"]].copy()
              .merge(prev_info.reset_index().rename(columns={"commit_hash": "hash"}),
                     on="hash", how="left")
              .merge(next_info.reset_index().rename(columns={"commit_hash": "hash"}),
                     on="hash", how="left")
              .merge(n_tags_180.reset_index().rename(columns={"commit_hash": "hash"}),
                     on="hash", how="left"))

    result["tags_last_180d"] = result["tags_last_180d"].fillna(0.0)

    # Compute temporal distances
    result["days_since_prev_tag"] = (
        (result["anchor_dt"] - result["prev_tag_dt"]).dt.total_seconds() / 86400
    )  # NaN if no prev tag
    result["days_to_next_tag"] = (
        (result["next_tag_dt"] - result["anchor_dt"]).dt.total_seconds() / 86400
    )  # NaN if no next tag

    # release_cycle_position ∈ [0,1]: NaN if either side is missing
    total_cycle = result["days_since_prev_tag"] + result["days_to_next_tag"]
    result["release_cycle_position"] = (
        result["days_since_prev_tag"] / total_cycle.clip(lower=1e-9)
    )
    missing_either = (result["days_since_prev_tag"].isna() |
                      result["days_to_next_tag"].isna())
    result.loc[missing_either, "release_cycle_position"] = float("nan")

    result["has_prev_tag"] = result["days_since_prev_tag"].notna().astype(int)
    result["has_next_tag"] = result["days_to_next_tag"].notna().astype(int)

    return result


# ---------------------------------------------------------------------------
# activity_since_last_tag
# ---------------------------------------------------------------------------

def compute_activity(ci: pd.DataFrame,
                     tag_feat: pd.DataFrame,
                     pr_filt: pd.DataFrame,
                     iss_filt: pd.DataFrame) -> pd.Series:
    """
    Monthly rate of (PR + issue) creations in [prev_tag_dt, anchor]
    (or [anchor-180d, anchor] if no tag before anchor).
    """
    prs = pr_filt.copy()
    prs["created_dt"] = pd.to_datetime(prs["created_at"], utc=True, errors="coerce")
    iss = iss_filt.copy()
    iss["created_dt"] = pd.to_datetime(iss["created_at"], utc=True, errors="coerce")

    prs_long = _long_form(prs[["fc_hash", "vcc_hash", "created_dt"]])
    iss_long = _long_form(iss[["fc_hash", "vcc_hash", "created_dt"]])

    ref = ci[["hash", "anchor_dt"]].merge(
        tag_feat[["hash", "prev_tag_dt"]], on="hash", how="left"
    ).copy()
    ref["window_start"] = ref["prev_tag_dt"].where(
        ref["prev_tag_dt"].notna(),
        ref["anchor_dt"] - pd.Timedelta(days=180)
    )
    ref["days"] = (ref["anchor_dt"] - ref["window_start"]).dt.total_seconds() / 86400
    ref["days"] = ref["days"].clip(lower=1)

    def count_in_window(events_long, ref_df):
        merged = events_long.rename(columns={"commit_hash": "hash"}).merge(
            ref_df[["hash", "anchor_dt", "window_start"]], on="hash", how="inner"
        )
        in_window = merged[
            (merged["created_dt"] >= merged["window_start"]) &
            (merged["created_dt"] <= merged["anchor_dt"])
        ]
        return in_window.groupby("hash").size()

    pr_counts  = count_in_window(prs_long, ref)
    iss_counts = count_in_window(iss_long, ref)

    total = pr_counts.add(iss_counts, fill_value=0)
    total = total.reindex(ref["hash"]).fillna(0)
    days  = ref.set_index("hash")["days"]
    return (total / days * 30).rename("activity_since_last_tag")


# ---------------------------------------------------------------------------
# has_sdlc_data  (repo-level)
# ---------------------------------------------------------------------------

def compute_has_sdlc_data(ci: pd.DataFrame,
                          pr_filt: pd.DataFrame,
                          iss_filt: pd.DataFrame) -> pd.Series:
    """
    has_sdlc_data = 1 if the commit's repo has GitHub PR/issue data in the
    filtered tables; 0 for email-workflow repos (Linux, radare2, OpenBSD, SQLite).

    Logic: any commit from the same repo appearing as fc_hash or vcc_hash in
    the filtered tables → the repo uses GitHub → has_sdlc_data=1 for all
    commits from that repo.
    """
    sdlc_hashes: set = set()
    for filt_df in [pr_filt, iss_filt]:
        for col in ["fc_hash", "vcc_hash"]:
            sdlc_hashes.update(filt_df[col].dropna().unique())

    # Map those hashes to repo_url via commit_info
    ci_idx = ci.set_index("hash")
    repos_with_sdlc = set(
        ci_idx.loc[ci_idx.index.intersection(sdlc_hashes), "repo_url"].dropna()
    )

    result = ci["repo_url"].isin(repos_with_sdlc).astype(int)
    result.name = "has_sdlc_data"
    result.index = ci.index
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [sdlc_feat] %(levelname)s  %(message)s",
    )
    log = logging.getLogger()
    log.info("=== compute_sdlc_features.py ===")

    FEAT.mkdir(parents=True, exist_ok=True)

    # ── Load ─────────────────────────────────────────────────────────────────
    log.info("Loading inputs...")
    ci       = load_commits()
    pr_filt  = pd.read_csv(PR_FILT)
    iss_filt = pd.read_csv(ISS_FILT)
    tag_filt = pd.read_csv(TAG_FILT)
    log.info(f"  commits: {len(ci)}, PRs: {len(pr_filt):,}, "
             f"issues: {len(iss_filt):,}, tags: {len(tag_filt):,}")

    # ── has_sdlc_data ─────────────────────────────────────────────────────────
    log.info("Computing has_sdlc_data...")
    has_sdlc = compute_has_sdlc_data(ci, pr_filt, iss_filt)
    ci["has_sdlc_data"] = has_sdlc.values
    log.info(f"  has_sdlc_data=1: {has_sdlc.sum()} / {len(ci)}")

    # ── PR features ──────────────────────────────────────────────────────────
    log.info("Computing PR features...")
    pr_feat = compute_pr_features(ci, pr_filt)
    for W in SCALES:
        log.info(f"  pr_count_{W}d > 0: "
                 f"{(pr_feat[f'pr_count_{W}d'] > 0).sum()} / {len(pr_feat)}")

    pr_out = (ci[["hash", "repo_url", "commit_type", "y_binary"]]
              .drop_duplicates(subset=["hash"])
              .merge(pr_feat[["hash", "pr_age_median"] +
                              [f"pr_count_{W}d" for W in SCALES]],
                     on="hash", how="left"))
    for col in ["pr_age_median"] + [f"pr_count_{W}d" for W in SCALES]:
        pr_out[col] = pr_out[col].fillna(0.0)
    pr_out.to_csv(PR_FEAT, index=False)

    # ── Issue features ───────────────────────────────────────────────────────
    log.info("Computing issue features...")
    iss_feat = compute_issue_features(ci, iss_filt)
    for W in SCALES:
        log.info(f"  issue_open_{W}d > 0: "
                 f"{(iss_feat[f'issue_open_{W}d'] > 0).sum()} / {len(iss_feat)}")

    iss_out = (ci[["hash", "repo_url", "commit_type", "y_binary"]]
               .drop_duplicates(subset=["hash"])
               .merge(iss_feat[["hash", "issue_age_median"] +
                                [f"issue_open_{W}d" for W in SCALES]],
                      on="hash", how="left"))
    for col in ["issue_age_median"] + [f"issue_open_{W}d" for W in SCALES]:
        iss_out[col] = iss_out[col].fillna(0.0)
    iss_out.to_csv(ISS_FEAT, index=False)

    # ── Tag features ─────────────────────────────────────────────────────────
    log.info("Computing tag features...")
    tag_feat = compute_tag_features(ci, tag_filt)
    log.info(f"  has_prev_tag : {tag_feat['has_prev_tag'].sum()} / {len(tag_feat)}")
    log.info(f"  has_next_tag : {tag_feat['has_next_tag'].sum()} / {len(tag_feat)}")
    log.info(f"  cycle_pos available: "
             f"{tag_feat['release_cycle_position'].notna().sum()} / {len(tag_feat)}")

    tag_out = (ci[["hash", "repo_url", "commit_type", "y_binary"]]
               .drop_duplicates(subset=["hash"])
               .merge(tag_feat[["hash",
                                 "prev_tag_name", "prev_tag_dt",
                                 "next_tag_name", "next_tag_dt",
                                 "days_since_prev_tag", "days_to_next_tag",
                                 "release_cycle_position", "has_prev_tag",
                                 "has_next_tag", "tags_last_180d"]],
                      on="hash", how="left"))
    tag_out["tags_last_180d"] = tag_out["tags_last_180d"].fillna(0.0)
    tag_out[["has_prev_tag", "has_next_tag"]] = \
        tag_out[["has_prev_tag", "has_next_tag"]].fillna(0).astype(int)
    # prev/next tag names and datetimes: keep NaN when absent
    # days_since_prev_tag, days_to_next_tag, release_cycle_position: keep NaN
    tag_out.to_csv(TAG_FEAT, index=False)

    # ── Base6 features ───────────────────────────────────────────────────────
    log.info("Building base6 features...")
    b6_keep = ["hash", "repo_url", "author_date_raw", "commit_type", "y_binary"]
    if "cwe_id" in ci.columns:
        b6_keep.insert(3, "cwe_id")
    base6 = (ci[b6_keep].drop_duplicates(subset=["hash"])
             .rename(columns={"author_date_raw": "author_date"})
             .merge(pr_feat[["hash", "pr_age_median", "pr_count_180d"]],
                    on="hash", how="left")
             .merge(iss_feat[["hash", "issue_age_median", "issue_open_180d"]],
                    on="hash", how="left")
             .merge(tag_feat[["hash", "days_since_prev_tag", "tags_last_180d"]],
                    on="hash", how="left"))

    for col in ["pr_age_median", "pr_count_180d", "issue_age_median",
                "issue_open_180d", "tags_last_180d"]:
        base6[col] = base6[col].fillna(0.0)
    # days_since_prev_tag: keep NaN

    b6_out_cols = ["hash", "repo_url", "author_date", "commit_type", "y_binary",
                   "issue_age_median", "pr_age_median", "days_since_prev_tag",
                   "tags_last_180d", "pr_count_180d", "issue_open_180d"]
    if "cwe_id" in base6.columns:
        b6_out_cols.insert(3, "cwe_id")
    b6_out_cols = [c for c in b6_out_cols if c in base6.columns]
    base6[b6_out_cols].to_csv(BASE6, index=False)

    # ── Derived features ─────────────────────────────────────────────────────
    log.info("Computing derived features...")
    activity = compute_activity(ci, tag_feat, pr_filt, iss_filt)

    pr_to_issue_ratio = (
        pr_feat.set_index("hash")["pr_90d_count"] /
        iss_feat.set_index("hash")["iss_90d_count"].clip(lower=1)
    )
    pr_to_issue_ratio.name = "pr_to_issue_open_ratio_90d"

    # ── Final table ──────────────────────────────────────────────────────────
    log.info("Building final feature table...")
    anchor_date_col = "committer_date" if "committer_date" in ci.columns else "author_date"
    final = (ci[["hash", "repo_url", anchor_date_col, "y_binary", "has_sdlc_data"]]
             .drop_duplicates(subset=["hash"])
             .rename(columns={anchor_date_col: "commit_datetime"})
             # PR features
             .merge(pr_feat[["hash", "pr_count_30d", "pr_count_90d", "pr_count_180d",
                              "pr_age_median", "pr_merge_or_close_rate_180d"]],
                    on="hash", how="left")
             # Issue features
             .merge(iss_feat[["hash", "issue_open_30d", "issue_open_90d", "issue_open_180d",
                               "issue_age_median", "issue_close_rate_180d"]],
                    on="hash", how="left")
             # Tag features — raw tag objects (name + datetime) + derived features
             .merge(tag_feat[["hash",
                               "prev_tag_name", "prev_tag_dt",
                               "next_tag_name", "next_tag_dt",
                               "days_since_prev_tag", "days_to_next_tag",
                               "release_cycle_position", "has_prev_tag",
                               "has_next_tag", "tags_last_180d"]],
                    on="hash", how="left"))

    # Merge activity and ratio
    final = (final
             .merge(activity.reset_index().rename(columns={"index": "hash"}),
                    on="hash", how="left")
             .merge(pr_to_issue_ratio.reset_index().rename(columns={"index": "hash"}),
                    on="hash", how="left"))

    # Fill numeric zeros (not tag distances — keep NaN)
    zero_fill = (
        [f"pr_count_{W}d"     for W in SCALES] +
        [f"issue_open_{W}d"   for W in SCALES] +
        ["pr_age_median", "pr_merge_or_close_rate_180d", "pr_to_issue_open_ratio_90d",
         "issue_age_median", "issue_close_rate_180d",
         "tags_last_180d", "activity_since_last_tag",
         "has_prev_tag", "has_next_tag"]
    )
    for col in zero_fill:
        if col in final.columns:
            final[col] = final[col].fillna(0.0)

    final["has_issue_pr_gap"] = (
        (final["issue_open_180d"] > 0) & (final["pr_count_180d"] == 0)
    ).astype(int)

    out_cols = (
        ["hash", "repo_url", "commit_datetime", "y_binary", "has_sdlc_data"] +
        [f"pr_count_{W}d"   for W in SCALES] +
        ["pr_age_median", "pr_merge_or_close_rate_180d", "pr_to_issue_open_ratio_90d"] +
        [f"issue_open_{W}d" for W in SCALES] +
        ["issue_age_median", "issue_close_rate_180d"] +
        # Raw tag objects for graph nodes
        ["prev_tag_name", "prev_tag_dt", "next_tag_name", "next_tag_dt"] +
        # Derived tag features
        ["days_since_prev_tag", "days_to_next_tag", "release_cycle_position",
         "has_prev_tag", "has_next_tag", "tags_last_180d",
         "activity_since_last_tag", "has_issue_pr_gap"]
    )
    out_cols = [c for c in out_cols if c in final.columns]
    final[out_cols].to_csv(FINAL, index=False)

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info(f"\n=== Final Feature Summary ({len(final)} commits) ===")
    log.info(f"  has_sdlc_data=1           : {final['has_sdlc_data'].sum()}")
    for W in SCALES:
        log.info(f"  pr_count_{W}d > 0        : {(final[f'pr_count_{W}d'] > 0).sum()}")
    for W in SCALES:
        log.info(f"  issue_open_{W}d > 0      : {(final[f'issue_open_{W}d'] > 0).sum()}")
    log.info(f"  has_prev_tag              : {final['has_prev_tag'].sum()}")
    log.info(f"  has_next_tag              : {final['has_next_tag'].sum()}")
    log.info(f"  release_cycle_pos avail.  : {final['release_cycle_position'].notna().sum()}")
    log.info(f"  tags_last_180d > 0        : {(final['tags_last_180d'] > 0).sum()}")
    log.info(f"  activity > 0              : {(final['activity_since_last_tag'] > 0).sum()}")
    log.info(f"  has_issue_pr_gap          : {final['has_issue_pr_gap'].sum()}")
    log.info(f"\nFiles written to {FEAT}/")
    log.info("Done.")


if __name__ == "__main__":
    main()
