#!/usr/bin/env python3
"""
extract_normal_commits_v2.py — Normal commit extraction with Option A snapshots

Changes vs v1 (extract_normal_commits.py):
  1. Single row per function (Option A):
       Drops the before_change=True/False dual-row design.
       Each function row has BOTH code (post-commit) and code_before (pre-commit).
         MODIFY/REFACTOR : code=post body, code_before=pre body from source_code_before
         ADD             : code=post body, code_before=''
         DELETE          : code='',        code_before=pre body
         RENAME          : code=new body,  code_before=old body (one row, new name)

  2. Schema aligned with function_extraction_v5.py:
       - commit_label -> commit_type  (in function, file, ownership rows)
       - before_change dropped
       - code_before, loc_before, complexity_before, tokens_before added to function rows

  3. Output dir: data/normal_commits_v2/
       Output files: function_info_normal_v2_job_{N}.csv etc.

Everything else (sampling, ownership, file rows, main loop) is identical to v1.

Usage:
  python src/extract_normal_commits_v2.py --job-id 0 --num-jobs 5
  # or with existing sampled hashes (skip Phase 1, re-extract functions only):
  python src/extract_normal_commits_v2.py --job-id 0 --num-jobs 5 \\
      --output-dir data/normal_commits_v2
"""

import argparse
import ast
import difflib
import hashlib
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
from git import Repo
from pydriller import Repository as PyDrillerRepo

_DATA = Path(__file__).resolve().parents[1] / "DATA_FINAL"

# ---------------------------------------------------------------------------
# Constants (same as v1)
# ---------------------------------------------------------------------------

RATIO = 5
FUZZY_RENAME_THRESHOLD = 0.7
REFACTOR_METHOD_THRESHOLD = 5
C_CPP_EXTENSIONS = ('.c', '.h', '.ec', '.ecp', '.pgc',
                    '.cpp', '.cxx', '.cc', '.pcc', '.hpp')
OWNERSHIP_WINDOWS = [30, 90, 180]
DEV_ID_SALT = "ICVul++_2026_ownership"


def is_skipped(repo_url: str) -> bool:
    explicit = {
        'https://github.com/torvalds/linux',
        'https://github.com/mjg59/linux',
        'https://github.com/gregkh/linux',
        'https://github.com/ruscur/linux',
    }
    if repo_url in explicit:
        return True
    name = repo_url.rstrip('/').split('/')[-1].replace('.git', '').lower()
    return name == 'linux'


# ---------------------------------------------------------------------------
# v2 column schemas — aligned with function_extraction_v5.py
# ---------------------------------------------------------------------------

COMMIT_COLS = [
    'hash', 'msg', 'author', 'author_date', 'author_timezone',
    'committer', 'committer_date', 'committer_timezone',
    'in_main_branch', 'merge', 'parents',
    'num_lines_deleted', 'num_lines_added', 'num_lines_changed', 'num_files_changed',
    'dmm_unit_size', 'dmm_unit_complexity', 'dmm_unit_interfacing',
    'commit_type', 'cwe_id', 'repo_url',
]

FILE_COLS = [
    'hash', 'commit_type',          # v2: was commit_label
    'filename', 'old_path', 'new_path', 'change_type',
    'diff', 'diff_parsed',
    'num_lines_added', 'num_lines_deleted', 'code_after', 'code_before',
    'num_method_changed', 'num_lines_of_code', 'complexity', 'token_count',
]

FUNCTION_COLS = [
    'hash', 'commit_type',           # v2: was commit_label
    'name', 'filename',
    'num_lines_of_code', 'complexity', 'token_count',
    'parameters', 'signature', 'start_line', 'end_line', 'length',
    'top_nesting_level',
    'code',                          # post-commit body; '' for DELETE
    'code_before',                   # pre-commit body;  '' for ADD  (NEW in v2)
    'loc_before',                    # 0 for ADD                     (NEW in v2)
    'complexity_before',             # 0 for ADD                     (NEW in v2)
    'tokens_before',                 # 0 for ADD                     (NEW in v2)
    # before_change dropped in v2
    'function_change_type',
    'extraction_method',
]

OWNERSHIP_COLS = [
    'file_id', 'commit_hash', 'commit_type',  # v2: was commit_label
    'file_path',
    'window_days', 'window_start', 'window_end',
    'dev_id', 'dev_email', 'ownership_ratio', 'lines_owned',
    'edits_in_window', 'lines_added_in_window', 'lines_deleted_in_window',
    'total_lines', 'total_devs',
]

SAMPLE_COLS = ['hash', 'repo_url', 'author_date', 'commit_type']


# ---------------------------------------------------------------------------
# Data loading (same as v1)
# ---------------------------------------------------------------------------

def load_exclusions(mapping_csv: str) -> Tuple[Set[str], Set[str], pd.DataFrame]:
    gt = pd.read_csv(mapping_csv)
    gt['vcc_list'] = gt['vcc_hash'].apply(
        lambda v: ast.literal_eval(v)
        if pd.notna(v) and str(v).startswith('[')
        else ([v] if pd.notna(v) else [])
    )
    fc_hashes = set(gt['fc_hash'].dropna())
    vcc_hashes = set(h for lst in gt['vcc_list'] for h in lst if h)
    per_repo_vcc = (
        gt.groupby('repo_url')['vcc_list']
        .apply(lambda x: len(set(h for lst in x for h in lst if h)))
        .reset_index()
    )
    per_repo_vcc.columns = ['repo_url', 'vcc_count']
    return fc_hashes, vcc_hashes, per_repo_vcc


def load_repo_fc_hashes(mapping_csv: str) -> Dict[str, Set[str]]:
    gt = pd.read_csv(mapping_csv, usecols=['repo_url', 'fc_hash'])
    result: Dict[str, Set[str]] = {}
    for repo_url, group in gt.groupby('repo_url'):
        result[repo_url] = set(group['fc_hash'].dropna())
    return result


# ---------------------------------------------------------------------------
# Job assignment (same as v1)
# ---------------------------------------------------------------------------

def assign_repos_to_jobs(repo_urls: List[str], num_jobs: int) -> Dict[int, List[str]]:
    assignment: Dict[int, List[str]] = {j: [] for j in range(num_jobs)}
    for url in repo_urls:
        j = int(hashlib.md5(url.encode()).hexdigest(), 16) % num_jobs
        assignment[j].append(url)
    return assignment


# ---------------------------------------------------------------------------
# Cloning (same as v1)
# ---------------------------------------------------------------------------

def clone_or_get_repo(repo_url: str, cache_dir: str) -> Optional[str]:
    owner = repo_url.rstrip('/').split('/')[-2]
    name = repo_url.rstrip('/').split('/')[-1].replace('.git', '')
    local_path = os.path.join(cache_dir, f"{owner}__{name}")
    if os.path.exists(local_path):
        try:
            repo = Repo(local_path)
            _ = repo.git_dir
            return local_path
        except Exception:
            logging.warning(f"Corrupt clone at {local_path} — re-cloning")
            shutil.rmtree(local_path, ignore_errors=True)
    logging.info(f"Cloning {repo_url} -> {local_path}")
    os.makedirs(cache_dir, exist_ok=True)
    try:
        Repo.clone_from(repo_url, local_path, multi_options=['--no-single-branch'])
        return local_path
    except Exception as e:
        logging.error(f"Clone failed for {repo_url}: {e}")
        shutil.rmtree(local_path, ignore_errors=True)
        return None


# ---------------------------------------------------------------------------
# Phase 1: sampling via git log (same as v1)
# ---------------------------------------------------------------------------

def get_repo_commits(repo_path: str, repo_url: str) -> List[Tuple[str, str]]:
    try:
        result = subprocess.run(
            ['git', 'log', '--format=%H %aI', '--no-merges', '--first-parent'],
            cwd=repo_path, capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0:
            logging.error(f"git log failed for {repo_url}: {result.stderr.strip()}")
            return []
        commits = []
        for line in result.stdout.splitlines():
            line = line.strip()
            if line:
                h, date_str = line.split(' ', 1)
                commits.append((h, date_str))
        return commits
    except subprocess.TimeoutExpired:
        logging.error(f"git log timed out for {repo_url}")
        return []
    except Exception as e:
        logging.error(f"git log error for {repo_url}: {e}")
        return []


def time_stratified_sample(
    candidates: List[Tuple[str, str]], target_n: int, seed: int = 42,
) -> pd.DataFrame:
    df = pd.DataFrame(candidates, columns=['hash', 'author_date'])
    df['year'] = pd.to_datetime(df['author_date'], utc=True, errors='coerce').dt.year
    df = df.dropna(subset=['year'])
    if df.empty:
        return pd.DataFrame(columns=['hash', 'author_date'])
    samples = []
    for year, frac in df['year'].value_counts(normalize=True).items():
        n = max(1, round(frac * target_n))
        pool = df[df['year'] == year]
        samples.append(pool.sample(min(n, len(pool)), random_state=seed))
    return pd.concat(samples).drop_duplicates('hash').head(target_n)[['hash', 'author_date']]


def uniform_sample(
    candidates: List[Tuple[str, str]], target_n: int, seed: int = 42,
) -> pd.DataFrame:
    df = pd.DataFrame(candidates, columns=['hash', 'author_date'])
    return df.sample(min(target_n, len(df)), random_state=seed)[['hash', 'author_date']]


def sample_repo(
    repo_url: str, repo_path: str, target_n: int,
    all_excluded: Set[str], repo_fc_hashes: Set[str], seed: int,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    all_commits = get_repo_commits(repo_path, repo_url)
    if not all_commits or target_n == 0:
        return [], []

    hashes_ordered = [h for h, _ in all_commits]
    hash_to_idx = {h: i for i, h in enumerate(hashes_ordered)}
    adjacent: Set[str] = set()
    for fc in repo_fc_hashes:
        idx = hash_to_idx.get(fc)
        if idx is None:
            continue
        if idx > 0:
            adjacent.add(hashes_ordered[idx - 1])
        if idx < len(hashes_ordered) - 1:
            adjacent.add(hashes_ordered[idx + 1])

    full_excluded = all_excluded | adjacent
    candidates = [(h, d) for h, d in all_commits if h not in full_excluded]

    logging.info(
        f"{repo_url}: {len(all_commits)} commits, "
        f"{len(full_excluded & set(hashes_ordered))} excluded, "
        f"{len(candidates)} candidates, target_n={target_n}"
    )
    if not candidates:
        return [], []

    strat_df = time_stratified_sample(candidates, target_n, seed)
    unif_df = uniform_sample(candidates, target_n, seed)
    return (
        list(zip(strat_df['hash'], strat_df['author_date'])),
        list(zip(unif_df['hash'], unif_df['author_date'])),
    )


# ---------------------------------------------------------------------------
# Phase 2b helpers
# ---------------------------------------------------------------------------

def _is_c_cpp(filename: str) -> bool:
    return bool(filename) and filename.lower().endswith(C_CPP_EXTENSIONS)


def _get_method_code(source_code: Optional[str], start: int, end: int) -> str:
    if not source_code:
        return ''
    try:
        return '\n'.join(source_code.split('\n')[int(start) - 1: int(end)])
    except Exception:
        return ''


def _changed_methods_both(file):
    new_methods = file.methods
    old_methods = file.methods_before
    added = file.diff_parsed.get('added', [])
    deleted = file.diff_parsed.get('deleted', [])
    methods_after = {
        m for line, _ in added for m in new_methods
        if m.start_line <= line <= m.end_line
    }
    methods_before = {
        m for line, _ in deleted for m in old_methods
        if m.start_line <= line <= m.end_line
    }
    return methods_after, methods_before


def _classify_functions_v2(file, commit_hash: str) -> List[dict]:
    """
    v2: Option A single-row per function with code_before populated from source_code_before.

    Emit ONE row per changed function:
      MODIFY/REFACTOR : code=post body, code_before=pre body (looked up by name)
      ADD             : code=post body, code_before=''
      DELETE          : code='',        code_before=pre body, post metrics=0
      RENAME          : code=new body,  code_before=old body (new name, one row)

    Replaces the dual-row design (before_change=True/False) used in v1.
    """
    if not file.changed_methods:
        return []
    try:
        methods_after, methods_before = _changed_methods_both(file)
    except Exception:
        return []

    after_by_name = {m.name: m for m in methods_after}
    before_by_name = {m.name: m for m in methods_before}
    is_refactor = len(file.changed_methods) > REFACTOR_METHOD_THRESHOLD

    after_only = {n: m for n, m in after_by_name.items() if n not in before_by_name}
    before_only = {n: m for n, m in before_by_name.items() if n not in after_by_name}
    both_names = {n for n in after_by_name if n in before_by_name}

    rename_pairs: Dict[str, str] = {}  # old_name -> new_name
    for bn in list(before_only):
        best_score, best_an = 0.0, None
        for an in list(after_only):
            score = difflib.SequenceMatcher(None, bn, an).ratio()
            if score > best_score:
                best_score, best_an = score, an
        if best_score >= FUZZY_RENAME_THRESHOLD and best_an is not None:
            rename_pairs[bn] = best_an
    for bn, an in rename_pairs.items():
        before_only.pop(bn, None)
        after_only.pop(an, None)

    src = file.source_code or ''
    src_before = file.source_code_before or ''

    rows = []

    if is_refactor:
        # REFACTOR: emit after-side functions; code_before from source_code_before by name
        for m in after_by_name.values():
            pre_code = _get_method_code(src_before, m.start_line, m.end_line)
            # Try to find same name in before-side for better loc_before estimates
            pre_m = before_by_name.get(m.name)
            rows.append({
                'hash': commit_hash, 'commit_type': 'normal',
                'name': m.name, 'filename': file.filename,
                'num_lines_of_code': m.nloc, 'complexity': m.complexity,
                'token_count': m.token_count, 'parameters': str(m.parameters),
                'signature': m.long_name, 'start_line': m.start_line,
                'end_line': m.end_line, 'length': m.length,
                'top_nesting_level': m.top_nesting_level,
                'code': _get_method_code(src, m.start_line, m.end_line),
                'code_before': pre_code,
                'loc_before': pre_m.nloc if pre_m else 0,
                'complexity_before': pre_m.complexity if pre_m else 0,
                'tokens_before': pre_m.token_count if pre_m else 0,
                'function_change_type': 'REFACTOR',
                'extraction_method': 'normal_direct',
            })
        return rows

    # MODIFY: function in both before and after
    for n in both_names:
        m_after = after_by_name[n]
        m_before = before_by_name[n]
        rows.append({
            'hash': commit_hash, 'commit_type': 'normal',
            'name': m_after.name, 'filename': file.filename,
            'num_lines_of_code': m_after.nloc, 'complexity': m_after.complexity,
            'token_count': m_after.token_count, 'parameters': str(m_after.parameters),
            'signature': m_after.long_name, 'start_line': m_after.start_line,
            'end_line': m_after.end_line, 'length': m_after.length,
            'top_nesting_level': m_after.top_nesting_level,
            'code': _get_method_code(src, m_after.start_line, m_after.end_line),
            'code_before': _get_method_code(src_before, m_before.start_line, m_before.end_line),
            'loc_before': m_before.nloc,
            'complexity_before': m_before.complexity,
            'tokens_before': m_before.token_count,
            'function_change_type': 'MODIFY',
            'extraction_method': 'normal_direct',
        })

    # ADD: only in after
    for n, m in after_only.items():
        rows.append({
            'hash': commit_hash, 'commit_type': 'normal',
            'name': m.name, 'filename': file.filename,
            'num_lines_of_code': m.nloc, 'complexity': m.complexity,
            'token_count': m.token_count, 'parameters': str(m.parameters),
            'signature': m.long_name, 'start_line': m.start_line,
            'end_line': m.end_line, 'length': m.length,
            'top_nesting_level': m.top_nesting_level,
            'code': _get_method_code(src, m.start_line, m.end_line),
            'code_before': '',
            'loc_before': 0, 'complexity_before': 0, 'tokens_before': 0,
            'function_change_type': 'ADD',
            'extraction_method': 'normal_direct',
        })

    # DELETE: only in before → code='', code_before=pre body
    for n, m in before_only.items():
        rows.append({
            'hash': commit_hash, 'commit_type': 'normal',
            'name': m.name, 'filename': file.filename,
            'num_lines_of_code': 0, 'complexity': 0, 'token_count': 0,
            'parameters': str(m.parameters),
            'signature': m.long_name, 'start_line': 0, 'end_line': 0, 'length': 0,
            'top_nesting_level': m.top_nesting_level,
            'code': '',
            'code_before': _get_method_code(src_before, m.start_line, m.end_line),
            'loc_before': m.nloc,
            'complexity_before': m.complexity,
            'tokens_before': m.token_count,
            'function_change_type': 'DELETE',
            'extraction_method': 'normal_direct',
        })

    # RENAME: emit new name (after-side) with old body as code_before
    for bn, an in rename_pairs.items():
        m_after = after_by_name[an]
        m_before = before_by_name[bn]
        rows.append({
            'hash': commit_hash, 'commit_type': 'normal',
            'name': m_after.name, 'filename': file.filename,
            'num_lines_of_code': m_after.nloc, 'complexity': m_after.complexity,
            'token_count': m_after.token_count, 'parameters': str(m_after.parameters),
            'signature': m_after.long_name, 'start_line': m_after.start_line,
            'end_line': m_after.end_line, 'length': m_after.length,
            'top_nesting_level': m_after.top_nesting_level,
            'code': _get_method_code(src, m_after.start_line, m_after.end_line),
            'code_before': _get_method_code(src_before, m_before.start_line, m_before.end_line),
            'loc_before': m_before.nloc,
            'complexity_before': m_before.complexity,
            'tokens_before': m_before.token_count,
            'function_change_type': 'RENAME',
            'extraction_method': 'normal_direct',
        })

    return rows


# ---------------------------------------------------------------------------
# Phases 2a + 2b: commit + file + function features in ONE PyDriller call
# ---------------------------------------------------------------------------

def extract_all_features_batch(
    strat_pairs: List[Tuple[str, str]],
    repo_path: str,
    repo_url: str,
) -> Dict[str, Tuple[Optional[dict], List[dict], List[dict]]]:
    all_hashes = [h for h, _ in strat_pairs]
    results: Dict[str, Tuple[Optional[dict], List[dict], List[dict]]] = {}
    if not all_hashes:
        return results
    try:
        for c in PyDrillerRepo(
            path_to_repo=repo_path,
            only_commits=all_hashes,
        ).traverse_commits():
            commit_row: Optional[dict] = None
            try:
                commit_row = {
                    'hash': c.hash, 'msg': c.msg,
                    'author': c.author.email, 'author_date': str(c.author_date),
                    'author_timezone': c.author_timezone,
                    'committer': c.committer.email, 'committer_date': str(c.committer_date),
                    'committer_timezone': c.committer_timezone,
                    'in_main_branch': c.in_main_branch, 'merge': c.merge,
                    'parents': str(c.parents),
                    'num_lines_deleted': c.deletions, 'num_lines_added': c.insertions,
                    'num_lines_changed': c.lines, 'num_files_changed': c.files,
                    'dmm_unit_size': c.dmm_unit_size,
                    'dmm_unit_complexity': c.dmm_unit_complexity,
                    'dmm_unit_interfacing': c.dmm_unit_interfacing,
                    'commit_type': 'normal', 'cwe_id': None, 'repo_url': repo_url,
                }
            except Exception as e:
                logging.warning(f"Commit row failed for {c.hash}: {e}")

            file_rows: List[dict] = []
            func_rows: List[dict] = []
            try:
                for f in (c.modified_files or []):
                    if not _is_c_cpp(f.filename):
                        continue
                    file_rows.append({
                        'hash': c.hash, 'commit_type': 'normal',   # v2: was commit_label
                        'filename': f.filename, 'old_path': f.old_path, 'new_path': f.new_path,
                        'change_type': str(f.change_type), 'diff': f.diff,
                        'diff_parsed': str(f.diff_parsed),
                        'num_lines_added': f.added_lines, 'num_lines_deleted': f.deleted_lines,
                        'code_after': f.source_code, 'code_before': f.source_code_before,
                        'num_method_changed': len(f.changed_methods) if f.changed_methods else 0,
                        'num_lines_of_code': f.nloc, 'complexity': f.complexity,
                        'token_count': f.token_count,
                    })
                    func_rows.extend(_classify_functions_v2(f, c.hash))
            except Exception as e:
                logging.warning(f"File/func extraction failed for {c.hash}: {e}")

            results[c.hash] = (commit_row, file_rows, func_rows)

    except Exception as e:
        logging.error(f"Batch extraction failed for {repo_url}: {e}")
    return results


# ---------------------------------------------------------------------------
# Phase 2c: ownership (same as v1, only commit_label -> commit_type)
# ---------------------------------------------------------------------------

def _hash_dev_id(email: str) -> str:
    norm = email.lower().strip() if email else ''
    return hashlib.sha256(f"{DEV_ID_SALT}:{norm}".encode()).hexdigest()[:16]


def _git_blame_ownership(
    repo_path: str, commit_hash: str, file_path: str,
) -> Optional[Dict[str, int]]:
    try:
        result = subprocess.run(
            ['git', 'blame', '--line-porcelain', commit_hash, '--', file_path],
            cwd=repo_path, capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            return None
        ownership: Dict[str, int] = defaultdict(int)
        current_author = None
        for line in result.stdout.split('\n'):
            if line.startswith('author-mail '):
                current_author = line[12:].strip().strip('<>')
            elif line.startswith('\t') and current_author:
                ownership[current_author] += 1
        return dict(ownership)
    except subprocess.TimeoutExpired:
        logging.debug(f"git blame timed out for {file_path} at {commit_hash[:8]}")
        return None
    except Exception as e:
        logging.debug(f"git blame error: {e}")
        return None


def _git_log_activity(
    repo_path: str, file_path: str, end_date: datetime, window_days: int,
) -> Dict[str, Dict[str, int]]:
    try:
        since = (end_date - timedelta(days=window_days)).strftime('%Y-%m-%d')
        until = end_date.strftime('%Y-%m-%d')
        result = subprocess.run(
            ['git', 'log', f'--since={since}', f'--until={until}',
             '--numstat', '--format=COMMIT_BY:%ae', '--', file_path],
            cwd=repo_path, capture_output=True, text=True, timeout=60,
        )
        if result.returncode != 0:
            return {}
        activity: Dict[str, Dict[str, int]] = defaultdict(
            lambda: {'commits': 0, 'lines_added': 0, 'lines_deleted': 0}
        )
        current_author = None
        for line in result.stdout.strip().split('\n'):
            if line.startswith('COMMIT_BY:'):
                current_author = line[10:]
                if current_author:
                    activity[current_author]['commits'] += 1
            elif current_author and line and '\t' in line:
                parts = line.split('\t')
                if len(parts) >= 2:
                    try:
                        activity[current_author]['lines_added'] += (
                            int(parts[0]) if parts[0] != '-' else 0
                        )
                        activity[current_author]['lines_deleted'] += (
                            int(parts[1]) if parts[1] != '-' else 0
                        )
                    except ValueError:
                        pass
        return {k: dict(v) for k, v in activity.items()}
    except Exception as e:
        logging.debug(f"git log activity error: {e}")
        return {}


def extract_ownership_for_commit(
    commit_hash: str, repo_path: str, file_rows: List[dict],
    author_date_str: str,
) -> List[dict]:
    if not file_rows:
        return []
    try:
        commit_date = datetime.fromisoformat(author_date_str)
    except Exception:
        try:
            commit_date = pd.to_datetime(author_date_str, utc=True).to_pydatetime()
        except Exception:
            logging.debug(f"Cannot parse date {author_date_str} for ownership")
            return []

    rows = []
    for file_row in file_rows:
        file_path = file_row.get('new_path') or file_row.get('filename')
        if not file_path:
            continue

        ownership = _git_blame_ownership(repo_path, commit_hash, file_path)
        if not ownership:
            continue
        total_lines = sum(ownership.values())
        if total_lines == 0:
            continue
        total_devs = len(ownership)

        for window_days in OWNERSHIP_WINDOWS:
            window_start = commit_date - timedelta(days=window_days)
            activity = _git_log_activity(repo_path, file_path, commit_date, window_days)
            all_devs = set(ownership) | set(activity)
            for email in all_devs:
                lines_owned = ownership.get(email, 0)
                act = activity.get(email, {'commits': 0, 'lines_added': 0, 'lines_deleted': 0})
                if lines_owned == 0 and act['commits'] == 0:
                    continue
                rows.append({
                    'file_id': f"{commit_hash}_{file_path}",
                    'commit_hash': commit_hash,
                    'commit_type': 'normal',    # v2: was commit_label
                    'file_path': file_path,
                    'window_days': window_days,
                    'window_start': window_start.isoformat(),
                    'window_end': commit_date.isoformat(),
                    'dev_id': _hash_dev_id(email),
                    'dev_email': email,
                    'ownership_ratio': round(lines_owned / total_lines, 4),
                    'lines_owned': lines_owned,
                    'edits_in_window': act['commits'],
                    'lines_added_in_window': act['lines_added'],
                    'lines_deleted_in_window': act['lines_deleted'],
                    'total_lines': total_lines,
                    'total_devs': total_devs,
                })
    return rows


# ---------------------------------------------------------------------------
# Per-repo orchestration (same as v1)
# ---------------------------------------------------------------------------

def process_repo(
    repo_url: str,
    repo_path: str,
    target_n: int,
    all_excluded: Set[str],
    repo_fc_hashes: Set[str],
    seed: int,
    with_ownership: bool,
    ownership_workers: int = 1,
) -> Dict:
    result = {
        'sample_strat': [], 'sample_unif': [],
        'commits': [], 'files': [], 'functions': [], 'ownership': [],
    }

    strat_pairs, unif_pairs = sample_repo(
        repo_url, repo_path, target_n, all_excluded, repo_fc_hashes, seed
    )
    if not strat_pairs:
        return result

    for h, d in strat_pairs:
        result['sample_strat'].append(
            {'hash': h, 'repo_url': repo_url, 'author_date': d, 'commit_type': 'normal'}
        )
    for h, d in unif_pairs:
        result['sample_unif'].append(
            {'hash': h, 'repo_url': repo_url, 'author_date': d, 'commit_type': 'normal'}
        )

    features = extract_all_features_batch(strat_pairs, repo_path, repo_url)

    ownership_inputs = []
    for commit_hash, author_date in strat_pairs:
        commit_row, file_rows, func_rows = features.get(commit_hash, (None, [], []))
        if commit_row:
            result['commits'].append(commit_row)
        result['files'].extend(file_rows)
        result['functions'].extend(func_rows)
        if with_ownership and file_rows:
            ownership_inputs.append((commit_hash, author_date, file_rows))

    if ownership_inputs:
        if ownership_workers > 1:
            with ThreadPoolExecutor(max_workers=ownership_workers) as own_ex:
                futures_own = {
                    own_ex.submit(
                        extract_ownership_for_commit,
                        ch, repo_path, fr, ad,
                    ): ch
                    for ch, ad, fr in ownership_inputs
                }
                for fut in as_completed(futures_own):
                    try:
                        result['ownership'].extend(fut.result())
                    except Exception as e:
                        logging.warning(f"Ownership worker error: {e}")
        else:
            for commit_hash, author_date, file_rows in ownership_inputs:
                result['ownership'].extend(
                    extract_ownership_for_commit(commit_hash, repo_path, file_rows, author_date)
                )

    logging.info(
        f"{repo_url}: sampled {len(strat_pairs)} commits → "
        f"{len(result['commits'])} commit rows, "
        f"{len(result['files'])} file rows, "
        f"{len(result['functions'])} function rows, "
        f"{len(result['ownership'])} ownership rows"
    )
    return result


# ---------------------------------------------------------------------------
# Thread worker (same as v1)
# ---------------------------------------------------------------------------

def _repo_worker(
    repo_url: str,
    vcc_count: int,
    ratio: int,
    seed: int,
    repo_cache: str,
    all_excluded: Set[str],
    repo_fc_map: Dict[str, Set[str]],
    delete_after: bool,
    with_ownership: bool,
    ownership_workers: int = 1,
) -> Tuple[str, Dict, bool]:
    target_n = vcc_count * ratio
    repo_path = clone_or_get_repo(repo_url, repo_cache)
    if repo_path is None:
        return repo_url, {}, True

    repo_fc_hashes = repo_fc_map.get(repo_url, set())
    try:
        result = process_repo(
            repo_url, repo_path, target_n,
            all_excluded, repo_fc_hashes, seed, with_ownership,
            ownership_workers=ownership_workers,
        )
    except Exception as e:
        logging.error(f"process_repo exception for {repo_url}: {e}")
        result = {}

    if delete_after and repo_path and os.path.exists(repo_path):
        logging.info(f"Deleting cached repo: {repo_path}")
        shutil.rmtree(repo_path, ignore_errors=True)

    return repo_url, result, False


# ---------------------------------------------------------------------------
# I/O helpers (same as v1)
# ---------------------------------------------------------------------------

def _append_rows(rows: List[dict], path: str, cols: List[str], lock: threading.Lock) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows, columns=cols)
    with lock:
        header = not os.path.exists(path)
        df.to_csv(path, mode='a', header=header, index=False)


def _load_checkpoint(output_dir: str, job_id: int) -> Set[str]:
    path = os.path.join(output_dir, f'done_repos_job{job_id}.json')
    if os.path.exists(path):
        with open(path) as f:
            return set(json.load(f))
    return set()


def _save_checkpoint(
    output_dir: str, job_id: int, done: Set[str], lock: threading.Lock,
) -> None:
    path = os.path.join(output_dir, f'done_repos_job{job_id}.json')
    with lock:
        with open(path, 'w') as f:
            json.dump(sorted(done), f, indent=2)


def _write_status(
    output_dir: str, job_id: int, total_repos: int,
    done_count: int, failed_count: int,
    n_commits: int, n_files: int, n_functions: int, n_ownership: int,
    start_ts: float, lock: threading.Lock,
) -> None:
    elapsed = time.time() - start_ts
    rate = done_count / elapsed if elapsed > 0 else 0
    remaining = (total_repos - done_count) / rate if rate > 0 else None
    status = {
        'job_id': job_id,
        'repos_total': total_repos,
        'repos_done': done_count,
        'repos_failed': failed_count,
        'repos_remaining': total_repos - done_count,
        'pct_complete': round(done_count / total_repos * 100, 1) if total_repos else 0,
        'rows': {
            'commits': n_commits, 'files': n_files,
            'functions': n_functions, 'ownership': n_ownership,
        },
        'elapsed_s': round(elapsed, 1),
        'rate_repos_per_min': round(rate * 60, 2),
        'eta_s': round(remaining, 0) if remaining is not None else None,
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
    }
    path = os.path.join(output_dir, f'status_job_{job_id}.json')
    with lock:
        with open(path, 'w') as f:
            json.dump(status, f, indent=2)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Normal commit extraction v2 — Option A pre+post snapshots"
    )
    p.add_argument('--job-id', type=int, required=True)
    p.add_argument('--num-jobs', type=int, default=5)
    p.add_argument('--mapping-csv', default=str(_DATA / 'processed' / 'cve_fc_vcc_mapping.csv'))
    p.add_argument('--output-dir', default=str(_DATA / 'normals' / 'extraction_shards'))
    p.add_argument('--repo-cache', default=str(_DATA / 'repo_cache'))
    p.add_argument('--log-dir',    default=str(_DATA / 'logs'))
    p.add_argument('--ratio', type=int, default=RATIO)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--ownership-workers', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--delete-after', action='store_true')
    p.add_argument('--skip-ownership', action='store_true')
    p.add_argument('--log-level', default='INFO',
                   choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    p.add_argument('--dry-run', action='store_true')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    with_ownership = not args.skip_ownership

    os.makedirs(args.log_dir, exist_ok=True)
    log_file = os.path.join(args.log_dir, f'normal_extract_v2_job{args.job_id}.log')

    old_factory = logging.getLogRecordFactory()
    def _rf(*a, **kw):
        r = old_factory(*a, **kw)
        r.job_id = args.job_id
        return r
    logging.setLogRecordFactory(_rf)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s [job-%(job_id)s] %(levelname)s %(message)s',
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file)],
    )

    logging.info('=' * 60)
    logging.info(f'Normal Commit Extraction v2 (Option A)  job_id={args.job_id}/{args.num_jobs - 1}')
    logging.info(f'  mapping_csv  : {args.mapping_csv}')
    logging.info(f'  output_dir   : {args.output_dir}')
    logging.info(f'  repo_cache   : {args.repo_cache}')
    logging.info(f'  ratio        : 1:{args.ratio}')
    logging.info(f'  workers      : {args.workers}')
    logging.info(f'  delete_after : {args.delete_after}')
    logging.info(f'  ownership    : {with_ownership}')
    logging.info('=' * 60)

    fc_hashes, vcc_hashes, per_repo_vcc = load_exclusions(args.mapping_csv)
    repo_fc_map = load_repo_fc_hashes(args.mapping_csv)
    all_excluded = fc_hashes | vcc_hashes
    logging.info(f'Exclusions: {len(fc_hashes)} FC, {len(vcc_hashes)} VCC hashes')

    active_repos = sorted(
        r for r in per_repo_vcc.loc[per_repo_vcc['vcc_count'] > 0, 'repo_url']
        if not is_skipped(r)
    )
    skipped = [r for r in per_repo_vcc['repo_url'] if is_skipped(r)]
    if skipped:
        logging.info(f'Skipped (linux mirrors): {skipped}')
    logging.info(f'Active repos: {len(active_repos)}')

    assignment = assign_repos_to_jobs(active_repos, args.num_jobs)
    my_repos = assignment[args.job_id]
    vcc_lookup = per_repo_vcc.set_index('repo_url')['vcc_count']
    my_target = sum(int(vcc_lookup.get(r, 0)) * args.ratio for r in my_repos)
    logging.info(f'This job: {len(my_repos)} repos, target ~{my_target} commits')

    if args.dry_run:
        print(f'\nJob {args.job_id} — {len(my_repos)} repos, target ~{my_target}:')
        for r in sorted(my_repos):
            vc = int(vcc_lookup.get(r, 0))
            print(f'  {r}  vcc_count={vc}  target_n={vc * args.ratio}')
        return

    os.makedirs(args.output_dir, exist_ok=True)
    paths = {
        'sample_strat': os.path.join(args.output_dir, f'normal_commits_v2_job_{args.job_id}.csv'),
        'sample_unif':  os.path.join(args.output_dir, f'normal_commits_v2_uniform_job_{args.job_id}.csv'),
        'commits':      os.path.join(args.output_dir, f'commit_info_normal_v2_job_{args.job_id}.csv'),
        'files':        os.path.join(args.output_dir, f'file_info_normal_v2_job_{args.job_id}.csv'),
        'functions':    os.path.join(args.output_dir, f'function_info_normal_v2_job_{args.job_id}.csv'),
        'ownership':    os.path.join(args.output_dir, f'ownership_normal_v2_job_{args.job_id}.csv'),
    }
    col_map = {
        'sample_strat': SAMPLE_COLS, 'sample_unif': SAMPLE_COLS,
        'commits': COMMIT_COLS, 'files': FILE_COLS,
        'functions': FUNCTION_COLS, 'ownership': OWNERSHIP_COLS,
    }

    done_repos = _load_checkpoint(args.output_dir, args.job_id)
    if done_repos:
        logging.info(f'Resuming: {len(done_repos)} repos already done')

    pending = [r for r in my_repos if r not in done_repos]
    logging.info(f'Pending: {len(pending)} repos, {args.workers} worker(s)')

    write_lock = threading.Lock()
    ckpt_lock = threading.Lock()
    status_lock = threading.Lock()
    counter_lock = threading.Lock()

    totals = {'commits': 0, 'files': 0, 'functions': 0, 'ownership': 0, 'failed': 0}
    start_ts = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _repo_worker,
                repo_url,
                int(vcc_lookup.get(repo_url, 0)),
                args.ratio, args.seed, args.repo_cache,
                all_excluded, repo_fc_map,
                args.delete_after, with_ownership, args.ownership_workers,
            ): repo_url
            for repo_url in pending
        }

        completed = 0
        for future in as_completed(futures):
            repo_url = futures[future]
            try:
                repo_url_ret, result, failed = future.result()
            except Exception as e:
                logging.error(f"Worker exception for {repo_url}: {e}")
                failed, result, repo_url_ret = True, {}, repo_url

            if not failed and result:
                _append_rows(result.get('sample_strat', []), paths['sample_strat'], SAMPLE_COLS, write_lock)
                _append_rows(result.get('sample_unif', []),  paths['sample_unif'],  SAMPLE_COLS, write_lock)
                _append_rows(result.get('commits', []),      paths['commits'],      COMMIT_COLS, write_lock)
                _append_rows(result.get('files', []),        paths['files'],        FILE_COLS,   write_lock)
                _append_rows(result.get('functions', []),    paths['functions'],    FUNCTION_COLS, write_lock)
                _append_rows(result.get('ownership', []),    paths['ownership'],    OWNERSHIP_COLS, write_lock)

            with counter_lock:
                if failed:
                    totals['failed'] += 1
                else:
                    totals['commits']   += len(result.get('commits', []))
                    totals['files']     += len(result.get('files', []))
                    totals['functions'] += len(result.get('functions', []))
                    totals['ownership'] += len(result.get('ownership', []))
                done_repos.add(repo_url_ret)
                completed += 1
                snap = dict(totals)
                n_done = len(done_repos)

            _save_checkpoint(args.output_dir, args.job_id, done_repos, ckpt_lock)
            _write_status(
                args.output_dir, args.job_id, len(my_repos), n_done, snap['failed'],
                snap['commits'], snap['files'], snap['functions'], snap['ownership'],
                start_ts, status_lock,
            )
            logging.info(
                f'[{completed}/{len(pending)}] {repo_url_ret} '
                f'{"FAILED" if failed else "OK"} | '
                f'commits={snap["commits"]} files={snap["files"]} '
                f'funcs={snap["functions"]} own={snap["ownership"]}'
            )

    _write_status(
        args.output_dir, args.job_id, len(my_repos), len(done_repos), totals['failed'],
        totals['commits'], totals['files'], totals['functions'], totals['ownership'],
        start_ts, status_lock,
    )

    logging.info('=' * 60)
    logging.info(f'Job {args.job_id} DONE (v2 — Option A snapshots)')
    for k in ('commits', 'files', 'functions', 'ownership'):
        logging.info(f'  {k:12s}: {totals[k]:6d} rows -> {paths[k]}')
    if totals['failed']:
        logging.warning(f'  Failed repos: {totals["failed"]}')
    logging.info('=' * 60)


if __name__ == '__main__':
    main()
