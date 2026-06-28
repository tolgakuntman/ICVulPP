#!/usr/bin/env python3
"""
fix_sdlc_filtering.py

Re-generates the three filtered SDLC tables (v4):
  data/sdlc_filtered/pull_request_info_v4.csv
  data/sdlc_filtered/issue_info_v4.csv
  data/sdlc_filtered/release_tag_info_v4.csv

Changes vs v3:
  - Symmetric window for both FC and VCC commits (WINDOW days on each side).
    Previously FC used a narrow asymmetric window (−30d/+7d); now both use ±WINDOW.
  - Wider tag window (TAG_WINDOW_PRE / TAG_WINDOW_POST = 365d each side) so that
    'next tag after commit' is available for release_cycle_position feature.
  - Output goes to v4 files; v3 files are left intact.

Usage:
    cd /path/to/ICVul++
    python src/fix_sdlc_filtering.py

Run compute_sdlc_features.py afterwards to rebuild feature tables.
"""

import ast
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Dict, List

import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE   = Path(__file__).parent.parent
DATA   = BASE / "DATA_FINAL"
PROC   = DATA / "processed"
RAW    = DATA / "sdlc"
FILT   = DATA / "sdlc_filtered"
FILT.mkdir(parents=True, exist_ok=True)

CVE_MAP = PROC / "cve_fc_vcc_mapping.csv"
CI_CSV  = PROC / "commit_info.csv"
PR_RAW  = RAW  / "pr_export_v3.csv"
ISS_RAW = RAW  / "issues_export.csv"
TAG_RAW = RAW  / "release_tags_export.csv"

PR_OUT  = FILT / "pull_request_info_v4.csv"
ISS_OUT = FILT / "issue_info_v4.csv"
TAG_OUT = FILT / "release_tag_info_v4.csv"

# ---------------------------------------------------------------------------
# Window parameters
# ---------------------------------------------------------------------------
# PR / issue: symmetric window around each commit (same for FC and VCC).
# 180 days gives enough context for 30/90/180d multi-scale features downstream.
WINDOW = 180

# Tags: wider window to capture the release that comes AFTER the commit
# (used for days_to_next_tag / release_cycle_position).
TAG_WINDOW_PRE  = 365   # look 1 year back for prev tag
TAG_WINDOW_POST = 365   # look 1 year forward for next tag


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_hash(val) -> Optional[str]:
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


def _expand_vcc(val) -> List[str]:
    """Return ALL 40-char SHA hashes from a vcc_hash cell (list or scalar)."""
    if pd.isna(val) or val is None:
        return []
    s = str(val).strip()
    if s in ('', '[]', 'nan'):
        return []
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list):
            return [str(h).strip() for h in parsed if len(str(h).strip()) == 40]
        candidate = str(parsed).strip()
        return [candidate] if len(candidate) == 40 else []
    except Exception:
        return [s] if len(s) == 40 else []


def _to_utc(val) -> Optional[datetime]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, pd.Timestamp):
        if val.tzinfo is None:
            val = val.tz_localize("UTC")
        return val.to_pydatetime().astimezone(timezone.utc)
    if isinstance(val, datetime):
        if val.tzinfo is None:
            val = val.replace(tzinfo=timezone.utc)
        return val.astimezone(timezone.utc)
    try:
        dt = pd.Timestamp(val)
        if dt.tzinfo is None:
            dt = dt.tz_localize("UTC")
        return dt.to_pydatetime().astimezone(timezone.utc)
    except Exception:
        return None


def _utc_iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt is not None else None


def _repo_key(url: str) -> str:
    parts = str(url).rstrip('/').split('/')
    return f"{parts[-2]}/{parts[-1]}" if len(parts) >= 2 else url


def _in_window(series: pd.Series, since: datetime, until: datetime) -> pd.Series:
    return (series >= since) & (series <= until)


# ---------------------------------------------------------------------------
# Build expanded CVE mapping
# ---------------------------------------------------------------------------

def build_expanded_mapping(cve_map: pd.DataFrame,
                           hash_to_dt: Dict[str, datetime]) -> pd.DataFrame:
    """
    Returns a DataFrame with one row per (repo_url, fc_hash, vcc_hash) triple,
    with symmetric ±WINDOW windows for PR/issue filtering and ±TAG_WINDOW for
    release tag filtering.

    Columns: repo_url, repo_key, fc_hash, vcc_hash,
             fc_dt, vcc_dt,
             fc_since, fc_until,           # PR/issue window
             vcc_since, vcc_until,
             fc_tag_since, fc_tag_until,   # wider tag window
             vcc_tag_since, vcc_tag_until
    """
    rows = []
    for _, r in cve_map.iterrows():
        repo_url = str(r.get('repo_url', ''))
        repo_key = _repo_key(repo_url)
        fc_hash  = _parse_hash(r.get('fc_hash', None))
        vccs     = _expand_vcc(r.get('vcc_hash', None))

        if not vccs:
            vccs = [None]

        for vcc_hash in vccs:
            fc_dt  = hash_to_dt.get(fc_hash)  if fc_hash  else None
            vcc_dt = hash_to_dt.get(vcc_hash) if vcc_hash else None

            # Symmetric PR/issue windows
            fc_since  = (fc_dt  - timedelta(days=WINDOW)) if fc_dt  else None
            fc_until  = (fc_dt  + timedelta(days=WINDOW)) if fc_dt  else None
            vcc_since = (vcc_dt - timedelta(days=WINDOW)) if vcc_dt else None
            vcc_until = (vcc_dt + timedelta(days=WINDOW)) if vcc_dt else None

            # Wider tag windows (prev + next tag discovery)
            fc_tag_since  = (fc_dt  - timedelta(days=TAG_WINDOW_PRE))  if fc_dt  else None
            fc_tag_until  = (fc_dt  + timedelta(days=TAG_WINDOW_POST)) if fc_dt  else None
            vcc_tag_since = (vcc_dt - timedelta(days=TAG_WINDOW_PRE))  if vcc_dt else None
            vcc_tag_until = (vcc_dt + timedelta(days=TAG_WINDOW_POST)) if vcc_dt else None

            rows.append({
                'repo_url'     : repo_url,
                'repo_key'     : repo_key,
                'fc_hash'      : fc_hash,
                'vcc_hash'     : vcc_hash,
                'fc_dt'        : fc_dt,
                'vcc_dt'       : vcc_dt,
                'fc_since'     : fc_since,
                'fc_until'     : fc_until,
                'vcc_since'    : vcc_since,
                'vcc_until'    : vcc_until,
                'fc_tag_since' : fc_tag_since,
                'fc_tag_until' : fc_tag_until,
                'vcc_tag_since': vcc_tag_since,
                'vcc_tag_until': vcc_tag_until,
            })

    df = pd.DataFrame(rows).drop_duplicates(subset=['fc_hash', 'vcc_hash'])
    return df


# ---------------------------------------------------------------------------
# PR filtering
# ---------------------------------------------------------------------------

def filter_prs(mapping: pd.DataFrame, prs: pd.DataFrame) -> pd.DataFrame:
    prs = prs.copy()
    prs['created_at_dt'] = pd.to_datetime(prs['created_at'], utc=True, errors='coerce')
    prs['closed_at_dt']  = pd.to_datetime(prs['closed_at'],  utc=True, errors='coerce')
    prs_by_repo = {k: grp for k, grp in prs.groupby('repository_id')}

    rows_out = []
    for repo_key, grp in mapping.groupby('repo_key'):
        repo_prs = prs_by_repo.get(repo_key)
        if repo_prs is None or repo_prs.empty:
            continue

        for _, r in grp.iterrows():
            fc_since  = r['fc_since'];  fc_until  = r['fc_until']
            vcc_since = r['vcc_since']; vcc_until = r['vcc_until']

            mask_fc  = pd.Series(False, index=repo_prs.index)
            mask_vcc = pd.Series(False, index=repo_prs.index)

            if fc_since is not None:
                mask_fc |= (_in_window(repo_prs['created_at_dt'], fc_since, fc_until) |
                             _in_window(repo_prs['closed_at_dt'],  fc_since, fc_until))
            if vcc_since is not None:
                mask_vcc |= (_in_window(repo_prs['created_at_dt'], vcc_since, vcc_until) |
                              _in_window(repo_prs['closed_at_dt'],  vcc_since, vcc_until))

            matching = repo_prs[mask_fc | mask_vcc]
            if matching.empty:
                continue

            active = [t for t in [fc_since, vcc_since] if t is not None]
            union_since = min(active) if active else None
            active = [t for t in [fc_until, vcc_until] if t is not None]
            union_until = max(active) if active else None

            for idx, pr in matching.iterrows():
                in_f = bool(mask_fc.loc[idx])
                in_v = bool(mask_vcc.loc[idx])
                anchor = "fc|vcc" if (in_f and in_v) else ("fc" if in_f else "vcc")
                rows_out.append({
                    'pr_id'           : pr.get('pr_id'),
                    'fc_hash'         : r['fc_hash'],
                    'vcc_hash'        : r['vcc_hash'],
                    'pr_url'          : pr.get('pr_url'),
                    'opened_by_dev_id': pr.get('user_id'),
                    'closed_by_dev_id': None,
                    'created_at'      : pr.get('created_at'),
                    'closed_at'       : pr.get('closed_at'),
                    'state'           : pr.get('state'),
                    'title'           : pr.get('title'),
                    'window_since'    : _utc_iso(union_since),
                    'window_until'    : _utc_iso(union_until),
                    'matched_anchor'  : anchor,
                })

    logging.info(f"PR filter: {len(rows_out):,} rows")
    return pd.DataFrame(rows_out)


# ---------------------------------------------------------------------------
# Issue filtering
# ---------------------------------------------------------------------------

def filter_issues(mapping: pd.DataFrame, issues: pd.DataFrame) -> pd.DataFrame:
    issues = issues.copy()
    issues['created_at_dt'] = pd.to_datetime(issues['created_at'], utc=True, errors='coerce')
    issues['closed_at_dt']  = pd.to_datetime(issues['closed_at'],  utc=True, errors='coerce')
    issues_by_repo = {k: grp for k, grp in issues.groupby('repository_id')}

    rows_out = []
    for repo_key, grp in mapping.groupby('repo_key'):
        repo_issues = issues_by_repo.get(repo_key)
        if repo_issues is None or repo_issues.empty:
            continue

        for _, r in grp.iterrows():
            fc_since  = r['fc_since'];  fc_until  = r['fc_until']
            vcc_since = r['vcc_since']; vcc_until = r['vcc_until']

            mask_fc  = pd.Series(False, index=repo_issues.index)
            mask_vcc = pd.Series(False, index=repo_issues.index)

            if fc_since is not None:
                mask_fc |= (_in_window(repo_issues['created_at_dt'], fc_since, fc_until) |
                             _in_window(repo_issues['closed_at_dt'],  fc_since, fc_until))
            if vcc_since is not None:
                mask_vcc |= (_in_window(repo_issues['created_at_dt'], vcc_since, vcc_until) |
                              _in_window(repo_issues['closed_at_dt'],  vcc_since, vcc_until))

            matching = repo_issues[mask_fc | mask_vcc]
            if matching.empty:
                continue

            active = [t for t in [fc_since, vcc_since] if t is not None]
            union_since = min(active) if active else None
            active = [t for t in [fc_until, vcc_until] if t is not None]
            union_until = max(active) if active else None

            for idx, iss in matching.iterrows():
                in_f = bool(mask_fc.loc[idx])
                in_v = bool(mask_vcc.loc[idx])
                anchor = "fc|vcc" if (in_f and in_v) else ("fc" if in_f else "vcc")
                rows_out.append({
                    'issue_id'        : iss.get('issue_id'),
                    'fc_hash'         : r['fc_hash'],
                    'vcc_hash'        : r['vcc_hash'],
                    'opened_by_dev_id': iss.get('opened_by_dev_id'),
                    'created_at'      : iss.get('created_at'),
                    'closed_at'       : iss.get('closed_at'),
                    'labels'          : iss.get('labels'),
                    'window_since'    : _utc_iso(union_since),
                    'window_until'    : _utc_iso(union_until),
                    'matched_anchor'  : anchor,
                })

    logging.info(f"Issue filter: {len(rows_out):,} rows")
    return pd.DataFrame(rows_out)


# ---------------------------------------------------------------------------
# Tag filtering  (uses wider TAG_WINDOW columns)
# ---------------------------------------------------------------------------

def filter_tags(mapping: pd.DataFrame, tags: pd.DataFrame) -> pd.DataFrame:
    tags = tags.copy()

    for col in ('release_created_at', 'release_published_at'):
        if col in tags.columns:
            tags[col] = pd.to_datetime(tags[col], utc=True, errors='coerce')

    if 'release_created_at' in tags.columns and 'release_published_at' in tags.columns:
        tags['event_dt'] = tags['release_created_at'].fillna(tags['release_published_at'])
    elif 'release_created_at' in tags.columns:
        tags['event_dt'] = tags['release_created_at']
    elif 'release_published_at' in tags.columns:
        tags['event_dt'] = tags['release_published_at']
    else:
        logging.warning("release_tags_export.csv has no date column; tags output will be empty")
        return pd.DataFrame()

    tags = tags[tags['event_dt'].notna()].copy()
    tags_by_repo = {k: grp for k, grp in tags.groupby('repository_id')}

    rows_out = []
    for repo_key, grp in mapping.groupby('repo_key'):
        repo_tags = tags_by_repo.get(repo_key)
        if repo_tags is None or repo_tags.empty:
            continue

        for _, r in grp.iterrows():
            # Use the wider tag-specific windows
            fc_since  = r['fc_tag_since'];  fc_until  = r['fc_tag_until']
            vcc_since = r['vcc_tag_since']; vcc_until = r['vcc_tag_until']

            mask_fc  = pd.Series(False, index=repo_tags.index)
            mask_vcc = pd.Series(False, index=repo_tags.index)

            if fc_since is not None:
                mask_fc  |= _in_window(repo_tags['event_dt'], fc_since, fc_until)
            if vcc_since is not None:
                mask_vcc |= _in_window(repo_tags['event_dt'], vcc_since, vcc_until)

            matching = repo_tags[mask_fc | mask_vcc]
            if matching.empty:
                continue

            active = [t for t in [fc_since, vcc_since] if t is not None]
            union_since = min(active) if active else None
            active = [t for t in [fc_until, vcc_until] if t is not None]
            union_until = max(active) if active else None

            for idx, tag in matching.iterrows():
                in_f = bool(mask_fc.loc[idx])
                in_v = bool(mask_vcc.loc[idx])
                anchor = "fc|vcc" if (in_f and in_v) else ("fc" if in_f else "vcc")
                rows_out.append({
                    'tag_id'        : tag.get('tag_id'),
                    'tag_name'      : tag.get('tag_name'),
                    'fc_hash'       : r['fc_hash'],
                    'vcc_hash'      : r['vcc_hash'],
                    'created_at'    : tag['event_dt'].isoformat() if pd.notna(tag['event_dt']) else None,
                    'window_since'  : _utc_iso(union_since),
                    'window_until'  : _utc_iso(union_until),
                    'matched_anchor': anchor,
                })

    logging.info(f"Tag filter: {len(rows_out):,} rows")
    return pd.DataFrame(rows_out)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [sdlc_filter] %(levelname)s  %(message)s",
    )
    log = logging.getLogger()
    log.info("=== fix_sdlc_filtering.py (v4) ===")
    log.info(f"  PR/issue window : ±{WINDOW}d (symmetric, same for FC and VCC)")
    log.info(f"  Tag window      : -{TAG_WINDOW_PRE}d / +{TAG_WINDOW_POST}d")

    for p in [CVE_MAP, CI_CSV, PR_RAW, ISS_RAW, TAG_RAW]:
        if not p.exists():
            log.error(f"Required file missing: {p}")
            sys.exit(1)

    # 1. Commit datetimes
    log.info("Loading commit_info.csv...")
    ci = pd.read_csv(CI_CSV)
    date_col = "committer_date" if "committer_date" in ci.columns else "author_date"
    hash_to_dt: Dict[str, datetime] = {}
    for _, row in ci.iterrows():
        h = str(row.get('hash', '')).strip()
        if len(h) != 40:
            continue
        dt = _to_utc(row.get(date_col))
        if dt:
            hash_to_dt[h] = dt
    log.info(f"  Indexed {len(hash_to_dt)} commit datetimes")

    # 2. Expanded CVE mapping
    log.info("Loading CVE mapping and expanding VCC lists...")
    cve_map = pd.read_csv(CVE_MAP)
    mapping = build_expanded_mapping(cve_map, hash_to_dt)
    log.info(f"  Expanded pairs: {len(mapping)}  (repos: {mapping['repo_key'].nunique()})")
    log.info(f"  Pairs with FC anchor : {mapping['fc_dt'].notna().sum()}")
    log.info(f"  Pairs with VCC anchor: {mapping['vcc_dt'].notna().sum()}")

    FILT.mkdir(parents=True, exist_ok=True)

    # 3. PRs
    log.info("Loading raw PRs...")
    prs = pd.read_csv(PR_RAW)
    log.info(f"  {len(prs):,} rows, repos: {prs['repository_id'].nunique()}")
    log.info("Filtering PRs...")
    pr_out = filter_prs(mapping, prs)
    del prs
    pr_out.to_csv(PR_OUT, index=False)
    log.info(f"  Wrote {len(pr_out):,} rows → {PR_OUT.name}")

    # 4. Issues
    log.info("Loading raw issues...")
    issues = pd.read_csv(ISS_RAW)
    log.info(f"  {len(issues):,} rows, repos: {issues['repository_id'].nunique()}")
    log.info("Filtering issues...")
    iss_out = filter_issues(mapping, issues)
    del issues
    iss_out.to_csv(ISS_OUT, index=False)
    log.info(f"  Wrote {len(iss_out):,} rows → {ISS_OUT.name}")

    # 5. Tags
    log.info("Loading raw tags...")
    tags = pd.read_csv(TAG_RAW)
    log.info(f"  {len(tags):,} rows")
    log.info("Filtering tags...")
    tag_out = filter_tags(mapping, tags)
    del tags
    tag_out.to_csv(TAG_OUT, index=False)
    log.info(f"  Wrote {len(tag_out):,} rows → {TAG_OUT.name}")

    # 6. Coverage report
    log.info("\n=== Coverage Summary ===")
    all_hashes = set(mapping['fc_hash'].dropna()) | set(mapping['vcc_hash'].dropna())
    pr_hashes  = set(pr_out['fc_hash'].dropna())  | set(pr_out['vcc_hash'].dropna())
    iss_hashes = set(iss_out['fc_hash'].dropna())  | set(iss_out['vcc_hash'].dropna())
    tag_hashes = set(tag_out['fc_hash'].dropna())  | set(tag_out['vcc_hash'].dropna())
    log.info(f"  Total hashes in mapping       : {len(all_hashes)}")
    log.info(f"  Hashes with ≥1 PR             : {len(pr_hashes)}")
    log.info(f"  Hashes with ≥1 issue          : {len(iss_hashes)}")
    log.info(f"  Hashes with ≥1 tag            : {len(tag_hashes)}")
    log.info(f"  Hashes with no SDLC data      : {len(all_hashes - pr_hashes - iss_hashes)}")

    log.info("\nDone. Run compute_sdlc_features.py to rebuild feature tables.")


if __name__ == "__main__":
    main()
