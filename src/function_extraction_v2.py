#!/usr/bin/env python3
"""
FC-Anchored Function, File & Hunk Extraction Pipeline (v2)

Design philosophy:
  - The FC is the ground truth for which code is vulnerability-relevant.
  - For FC:   extract changed functions (before + after) via pydriller.
              If no functions found for a file, fall back to diff hunk windows.
  - For VCC:  find the same functions in the VCC snapshot by name (exact → fuzzy).
              For hunk fallback, match hunk content in the VCC file.
  - No git blame required — the FC's changed_methods and diff drive everything.

Outputs:
  file_info_v2.csv     — file-level records for FC and VCC (matches file_columns schema)
  function_info_v2.csv — function-level records (matches function_columns schema)
  hunk_info_v2.csv     — hunk-level records, same schema as function_info + node_type='hunk'
                         used when a file has no functions (macros, typedefs, global vars)

Multiprocessing:
  - Task unit: one FC hash + all its linked VCCs
  - ProcessPoolExecutor(max_workers) — each worker creates its own Repo object
  - Safe for concurrent reads from the same git repo directory
  - Tuned for 8 cores / 8 GB RAM on VSC (use --workers 8)

Usage:
  # Smoke test (tensorflow, 20 pairs, 4 workers):
  python src/function_extraction_v2.py \\
      --smoke-test \\
      --repo-cache /tmp/repo_cache \\
      --output-dir data_new/processed_v2 \\
      --workers 4

  # Single repo, all pairs:
  python src/function_extraction_v2.py \\
      --repo-url https://github.com/tensorflow/tensorflow \\
      --repo-cache /scratch/repo_cache \\
      --output-dir data_new/processed_v2 \\
      --workers 8

  # All repos (VSC job):
  python src/function_extraction_v2.py \\
      --repo-cache /scratch/repo_cache \\
      --output-dir data_new/processed_v2 \\
      --workers 8
"""

import os
import sys
import re
import ast
import logging
import argparse
import time
import random
import shutil
import hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Tuple
from difflib import SequenceMatcher
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import lizard
from git import Repo, GitCommandError
from pydriller import Repository as PyDrillerRepo

sys.path.insert(0, str(Path(__file__).parent))
from data_structure import file_columns, function_columns

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

C_CPP_EXTENSIONS = ('.c', '.h', '.ec', '.ecp', '.pgc', '.cpp', '.cxx', '.cc', '.pcc', '.hpp')
FUZZY_MATCH_THRESHOLD = 0.7     # min SequenceMatcher ratio to accept a function rename
_SHA_RE = re.compile(r'^[0-9a-f]{40}$')
def _is_sha(s: str) -> bool:
    """Return True iff s is a full 40-char git SHA (not a file path)."""
    return bool(_SHA_RE.match(s))
HUNK_CONTEXT_LINES = 10         # lines before/after the changed block to include
HUNK_GROUP_GAP = 5              # merge deleted line groups within this many lines
HUNK_CONTENT_MATCH_THRESHOLD = 0.5  # min ratio for content-match in VCC file

# Repos to skip: linux kernel and its mirrors.
# Maintained via email/mailing-list; no GitHub issues/PRs → no useful SDLC data.
# Also the largest repo in the dataset (2,395 pairs) with blobless clone issues.
SKIP_REPOS = {
    'https://github.com/torvalds/linux',
    'https://github.com/mjg59/linux',
    'https://github.com/gregkh/linux',
    'https://github.com/ruscur/linux',
}

# hunk_columns = function_columns + ['node_type']
# node_type is appended after function_columns when writing hunk_info_v2.csv
HUNK_EXTRA_COLS = ['node_type']

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class FileRecord:
    hash: str
    commit_label: str
    filename: str
    old_path: str
    new_path: str
    change_type: str
    diff: str
    diff_parsed: str
    num_lines_added: int
    num_lines_deleted: int
    code_after: str
    code_before: str
    num_method_changed: int
    num_lines_of_code: int
    complexity: int
    token_count: int


@dataclass
class FunctionRecord:
    hash: str
    commit_label: str
    name: str
    filename: str
    num_lines_of_code: int
    complexity: int
    token_count: int
    parameters: str
    signature: str
    start_line: int
    end_line: int
    length: int
    top_nesting_level: int
    code: str
    before_change: str          # 'True' or 'False'


@dataclass
class HunkRecord:
    """
    Same schema as FunctionRecord + node_type='hunk'.
    name encodes location: hunk@{filename}:{start}-{end}
    Used for global-scope / header changes where no function boundary exists.
    """
    hash: str
    commit_label: str
    name: str                   # e.g. "hunk@reduce.h:142-148"
    filename: str
    num_lines_of_code: int      # lines in the snippet (including context)
    complexity: int             # from lizard on snippet (0 if unparseable)
    token_count: int
    parameters: str             # always ''
    signature: str              # e.g. "reduce.h:142-148"
    start_line: int             # context window start
    end_line: int               # context window end
    length: int                 # end_line - start_line + 1
    top_nesting_level: int
    code: str                   # the code snippet
    before_change: str
    node_type: str              # always 'hunk'


# ---------------------------------------------------------------------------
# Utility: file filter
# ---------------------------------------------------------------------------

def is_c_cpp(filename: Optional[str]) -> bool:
    if not filename:
        return False
    return filename.lower().endswith(C_CPP_EXTENSIONS)


# ---------------------------------------------------------------------------
# Utility: lizard parsing
# ---------------------------------------------------------------------------

def parse_functions_from_source(file_path: str, source: str) -> List[Dict]:
    """Parse all functions from raw source using lizard."""
    try:
        analysis = lizard.analyze_file.analyze_source_code(file_path, source)
        lines = source.split('\n')
        results = []
        for fn in analysis.function_list:
            start = max(0, fn.start_line - 1)
            end = min(len(lines), fn.end_line)
            results.append({
                'name': fn.name,
                'start_line': fn.start_line,
                'end_line': fn.end_line,
                'nloc': fn.nloc,
                'complexity': fn.cyclomatic_complexity,
                'token_count': fn.token_count,
                'parameters': fn.parameters,
                'signature': fn.long_name,
                'length': fn.end_line - fn.start_line + 1,
                'top_nesting_level': getattr(fn, 'top_nesting_level', 0),
                'code': '\n'.join(lines[start:end]),
            })
        return results
    except Exception:
        return []


def lizard_snippet_metrics(file_path: str, snippet: str) -> Tuple[int, int, int]:
    """
    Run lizard on a code snippet to get (nloc, complexity, token_count).
    Falls back to line count / 0 / 0 if lizard cannot parse.
    """
    try:
        analysis = lizard.analyze_file.analyze_source_code(file_path, snippet)
        nloc = sum(f.nloc for f in analysis.function_list) or len(snippet.splitlines())
        complexity = sum(f.cyclomatic_complexity for f in analysis.function_list)
        tokens = sum(f.token_count for f in analysis.function_list)
        return nloc, complexity, tokens
    except Exception:
        return len(snippet.splitlines()), 0, 0


# ---------------------------------------------------------------------------
# Utility: fuzzy function name matching
# ---------------------------------------------------------------------------

def find_function_by_name(
    target_name: str,
    candidates: List[Dict],
    threshold: float = FUZZY_MATCH_THRESHOLD,
) -> Optional[Dict]:
    """Exact match first, then fuzzy (SequenceMatcher) for renamed functions."""
    for fn in candidates:
        if fn['name'] == target_name:
            return fn

    best_ratio, best_fn = 0.0, None
    for fn in candidates:
        ratio = SequenceMatcher(None, target_name, fn['name']).ratio()
        if ratio > best_ratio:
            best_ratio, best_fn = ratio, fn

    if best_ratio >= threshold and best_fn is not None:
        return best_fn
    return None


# ---------------------------------------------------------------------------
# Utility: file path resolution across commits (handle renames)
# ---------------------------------------------------------------------------

def resolve_path_at_commit(
    repo: Repo,
    commit_hash: str,
    file_path: str,
) -> Optional[str]:
    """
    Find file_path at commit_hash, accounting for renames.
    1. Direct lookup
    2. Basename search in tree
    3. git log --follow rename tracking
    """
    try:
        repo.git.show(f'{commit_hash}:{file_path}', stdout_as_string=True)
        return file_path
    except GitCommandError:
        pass

    basename = os.path.basename(file_path)
    try:
        for tree_path in repo.git.ls_tree('-r', '--name-only', commit_hash).splitlines():
            if os.path.basename(tree_path) == basename and is_c_cpp(tree_path):
                return tree_path
    except GitCommandError:
        pass

    try:
        log_out = repo.git.log(
            '--follow', '--diff-filter=R', '--format=%H',
            '--name-only', '--', file_path
        )
        for line in log_out.splitlines():
            line = line.strip()
            if line and not _is_sha(line):   # it's a path, not a hash
                try:
                    repo.git.show(f'{commit_hash}:{line}', stdout_as_string=True)
                    return line
                except GitCommandError:
                    continue
    except GitCommandError:
        pass

    return None


def get_file_content_at_commit(
    repo: Repo, commit_hash: str, file_path: str
) -> Optional[str]:
    """Get raw file content at a specific commit, UTF-8 safe."""
    try:
        content = repo.git.show(f'{commit_hash}:{file_path}')
        return content.encode('utf-8', errors='replace').decode('utf-8')
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Hunk helpers
# ---------------------------------------------------------------------------

def group_consecutive_lines(line_numbers: List[int], gap: int = HUNK_GROUP_GAP) -> List[List[int]]:
    """
    Group line numbers into contiguous runs separated by at most `gap` lines.
    E.g. [1,2,3,8,9,20] with gap=5 → [[1,2,3,8,9], [20]]
    """
    if not line_numbers:
        return []
    sorted_lines = sorted(set(line_numbers))
    groups, current = [], [sorted_lines[0]]
    for ln in sorted_lines[1:]:
        if ln - current[-1] <= gap:
            current.append(ln)
        else:
            groups.append(current)
            current = [ln]
    groups.append(current)
    return groups


def extract_context_window(
    source: str,
    hunk_start: int,
    hunk_end: int,
    context: int = HUNK_CONTEXT_LINES,
) -> Tuple[str, int, int]:
    """
    Extract lines [hunk_start, hunk_end] ± context from source.
    Returns (snippet, window_start_line, window_end_line), all 1-indexed.
    """
    lines = source.split('\n')
    total = len(lines)
    win_start = max(1, hunk_start - context)
    win_end = min(total, hunk_end + context)
    snippet = '\n'.join(lines[win_start - 1: win_end])
    return snippet, win_start, win_end


def find_hunk_in_content(
    target_lines: List[str],
    vcc_lines: List[str],
    threshold: float = HUNK_CONTENT_MATCH_THRESHOLD,
) -> Optional[Tuple[int, int]]:
    """
    Find where target_lines (stripped) best match a window in vcc_lines.
    Returns (1-indexed start, end) or None if no match above threshold.
    Uses a sliding window with SequenceMatcher on the stripped text blocks.
    """
    if not target_lines or not vcc_lines:
        return None

    target_stripped = [l.strip() for l in target_lines if l.strip()]
    if not target_stripped:
        return None

    win_size = len(target_lines)
    best_ratio, best_start = 0.0, None

    for i in range(max(1, len(vcc_lines) - win_size + 1)):
        window = [l.strip() for l in vcc_lines[i: i + win_size]]
        ratio = SequenceMatcher(None, target_stripped, window).ratio()
        if ratio > best_ratio:
            best_ratio, best_start = ratio, i + 1  # 1-indexed

    if best_ratio >= threshold and best_start is not None:
        return best_start, best_start + win_size - 1
    return None


# ---------------------------------------------------------------------------
# FC processing: extract functions and (fallback) hunks
# ---------------------------------------------------------------------------

def _get_code(source: Optional[str], start: int, end: int) -> str:
    if not source:
        return ''
    lines = source.split('\n')
    return '\n'.join(lines[max(0, start - 1): end])


def changed_methods_both(file) -> Tuple[set, set]:
    """Return (methods_after, methods_before) for lines added/deleted in this file."""
    new_methods = file.methods
    old_methods = file.methods_before
    added = file.diff_parsed.get("added", [])
    deleted = file.diff_parsed.get("deleted", [])

    methods_after = {
        m for x in added for m in new_methods
        if m.start_line <= x[0] <= m.end_line
    }
    methods_before = {
        m for x in deleted for m in old_methods
        if m.start_line <= x[0] <= m.end_line
    }
    return methods_after, methods_before


def extract_fc_hunks(
    pydriller_file,
    fc_hash: str,
) -> List[HunkRecord]:
    """
    Fallback: called when no functions were found for a modified file at FC.
    Extracts diff hunk windows (changed lines ± context) as HunkRecords.
    Produces:
      - before_change='True'  from deleted lines in source_code_before
      - before_change='False' from added lines in source_code
    """
    f = pydriller_file
    hunks: List[HunkRecord] = []

    def _make_hunk(source: str, line_nos: List[int], before_change: str) -> List[HunkRecord]:
        if not source or not line_nos:
            return []
        out = []
        for group in group_consecutive_lines(line_nos):
            snippet, win_start, win_end = extract_context_window(
                source, group[0], group[-1]
            )
            if not snippet.strip():
                continue
            nloc, complexity, tokens = lizard_snippet_metrics(f.filename, snippet)
            hunk_name = f"hunk@{f.filename}:{group[0]}-{group[-1]}"
            out.append(HunkRecord(
                hash=fc_hash,
                commit_label='FC',
                name=hunk_name,
                filename=f.filename,
                num_lines_of_code=nloc,
                complexity=complexity,
                token_count=tokens,
                parameters='',
                signature=f"{f.filename}:{win_start}-{win_end}",
                start_line=win_start,
                end_line=win_end,
                length=win_end - win_start + 1,
                top_nesting_level=0,
                code=snippet,
                before_change=before_change,
                node_type='hunk',
            ))
        return out

    deleted_lines = [ln for ln, _ in f.diff_parsed.get('deleted', [])]
    added_lines = [ln for ln, _ in f.diff_parsed.get('added', [])]

    hunks.extend(_make_hunk(f.source_code_before, deleted_lines, 'True'))
    hunks.extend(_make_hunk(f.source_code, added_lines, 'False'))
    return hunks


def _pydriller_traverse(repo_path: str, fc_hash: str, max_retries: int = 5):
    """
    Traverse a single commit with pydriller, retrying on git config lock errors.
    pydriller writes 'git config diff.renames' on startup; parallel workers on
    the same repo can collide. Retry with exponential backoff + jitter.
    """
    for attempt in range(max_retries):
        try:
            commits = list(
                PyDrillerRepo(path_to_repo=repo_path, single=fc_hash).traverse_commits()
            )
            return commits
        except Exception as e:
            if 'lock' in str(e).lower() and attempt < max_retries - 1:
                wait = (2 ** attempt) * 0.1 + random.uniform(0, 0.1)
                logging.debug(f"Git lock on attempt {attempt+1}, retrying in {wait:.2f}s")
                time.sleep(wait)
            else:
                raise
    return []


def process_fc_commit(
    fc_hash: str,
    repo_path: str,
) -> Tuple[List[FileRecord], List[FunctionRecord], List[HunkRecord]]:
    """
    Process an FC commit with pydriller (same as ICVul) + hunk fallback.
    Returns (file_records, function_records, hunk_records).
    """
    file_records: List[FileRecord] = []
    func_records: List[FunctionRecord] = []
    hunk_records: List[HunkRecord] = []

    try:
        for commit in _pydriller_traverse(repo_path, fc_hash):
            for f in commit.modified_files:
                if not is_c_cpp(f.filename):
                    continue

                file_records.append(FileRecord(
                    hash=fc_hash,
                    commit_label='FC',
                    filename=f.filename,
                    old_path=f.old_path or '',
                    new_path=f.new_path or '',
                    change_type=str(f.change_type),
                    diff=f.diff or '',
                    diff_parsed=str(f.diff_parsed),
                    num_lines_added=f.added_lines,
                    num_lines_deleted=f.deleted_lines,
                    code_after=f.source_code or '',
                    code_before=f.source_code_before or '',
                    num_method_changed=len(f.changed_methods) if f.changed_methods else 0,
                    num_lines_of_code=f.nloc or 0,
                    complexity=f.complexity or 0,
                    token_count=f.token_count or 0,
                ))

                try:
                    methods_after, methods_before = changed_methods_both(f)
                except Exception:
                    methods_after, methods_before = set(), set()

                # --- Function records ---
                for m in methods_before:
                    func_records.append(FunctionRecord(
                        hash=fc_hash, commit_label='FC',
                        name=m.name, filename=m.filename,
                        num_lines_of_code=m.nloc, complexity=m.complexity,
                        token_count=m.token_count, parameters=str(m.parameters),
                        signature=m.long_name, start_line=m.start_line,
                        end_line=m.end_line, length=m.length,
                        top_nesting_level=getattr(m, 'top_nesting_level', 0),
                        code=_get_code(f.source_code_before, m.start_line, m.end_line),
                        before_change='True',
                    ))
                for m in methods_after:
                    func_records.append(FunctionRecord(
                        hash=fc_hash, commit_label='FC',
                        name=m.name, filename=m.filename,
                        num_lines_of_code=m.nloc, complexity=m.complexity,
                        token_count=m.token_count, parameters=str(m.parameters),
                        signature=m.long_name, start_line=m.start_line,
                        end_line=m.end_line, length=m.length,
                        top_nesting_level=getattr(m, 'top_nesting_level', 0),
                        code=_get_code(f.source_code, m.start_line, m.end_line),
                        before_change='False',
                    ))

                # --- Hunk fallback: only when NO functions found for this file ---
                if not methods_before and not methods_after:
                    hunk_records.extend(extract_fc_hunks(f, fc_hash))

    except Exception as e:
        logging.error(f"FC processing failed for {fc_hash}: {e}")

    return file_records, func_records, hunk_records


# ---------------------------------------------------------------------------
# VCC processing: find FC functions/hunks in VCC commit snapshot
# ---------------------------------------------------------------------------

def process_vcc_commit(
    vcc_hash: str,
    fc_func_records: List[FunctionRecord],
    fc_hunk_records: List[HunkRecord],
    fc_file_records: List[FileRecord],
    repo: Repo,
) -> Tuple[List[FileRecord], List[FunctionRecord], List[HunkRecord]]:
    """
    For each FC function/hunk, locate the equivalent in the VCC commit snapshot.
    Function lookup: by name (exact → fuzzy).
    Hunk lookup: by content matching in the VCC file.
    """
    vcc_file_records: List[FileRecord] = []
    vcc_func_records: List[FunctionRecord] = []
    vcc_hunk_records: List[HunkRecord] = []

    fc_file_by_name: Dict[str, FileRecord] = {fr.filename: fr for fr in fc_file_records}

    # ---- FUNCTION PATH ----
    # Primary: use before_change=True functions (FC deleted lines — the vulnerable version).
    # Fallback: use before_change=False functions (FC added lines — add-only fix commits).
    #   Add-only fixes add a guard/check inside an existing function without deleting anything,
    #   so methods_before is empty. The VCC still has that function, just without the fix.
    funcs_by_file: Dict[str, List[FunctionRecord]] = {}
    for fn in fc_func_records:
        if fn.before_change == 'True':
            funcs_by_file.setdefault(fn.filename, []).append(fn)
    # Fallback: if a file has no before functions, try after functions
    after_by_file: Dict[str, List[FunctionRecord]] = {}
    for fn in fc_func_records:
        if fn.before_change == 'False':
            after_by_file.setdefault(fn.filename, []).append(fn)
    for filename, after_funcs in after_by_file.items():
        if filename not in funcs_by_file:
            funcs_by_file[filename] = after_funcs

    # ---- HUNK PATH ----
    hunks_by_file: Dict[str, List[HunkRecord]] = {}
    for h in fc_hunk_records:
        if h.before_change == 'True':
            hunks_by_file.setdefault(h.filename, []).append(h)
    after_hunks_by_file: Dict[str, List[HunkRecord]] = {}
    for h in fc_hunk_records:
        if h.before_change == 'False':
            after_hunks_by_file.setdefault(h.filename, []).append(h)
    for filename, after_hunks in after_hunks_by_file.items():
        if filename not in hunks_by_file:
            hunks_by_file[filename] = after_hunks

    all_files = set(list(funcs_by_file.keys()) + list(hunks_by_file.keys()))
    if not all_files:
        return vcc_file_records, vcc_func_records, vcc_hunk_records

    processed_paths: set = set()

    for filename in all_files:
        fc_fr = fc_file_by_name.get(filename)
        candidate_path = (fc_fr.old_path if fc_fr and fc_fr.old_path else filename)

        vcc_path = resolve_path_at_commit(repo, vcc_hash, candidate_path)
        if not vcc_path or vcc_path in processed_paths:
            if not vcc_path:
                logging.debug(f"VCC {vcc_hash[:8]}: cannot resolve {candidate_path}")
            continue
        processed_paths.add(vcc_path)

        content = get_file_content_at_commit(repo, vcc_hash, vcc_path)
        if not content:
            logging.debug(f"VCC {vcc_hash[:8]}: empty content for {vcc_path}")
            continue

        vcc_lines = content.split('\n')
        vcc_functions = parse_functions_from_source(vcc_path, content)

        # File-level metrics
        analysis = lizard.analyze_file.analyze_source_code(vcc_path, content)
        vcc_file_records.append(FileRecord(
            hash=vcc_hash, commit_label='VCC',
            filename=os.path.basename(vcc_path),
            old_path=vcc_path, new_path=vcc_path,
            change_type='MODIFIED', diff='', diff_parsed='',
            num_lines_added=0, num_lines_deleted=0,
            code_after='', code_before=content,
            num_method_changed=len(analysis.function_list),
            num_lines_of_code=len(vcc_lines),
            complexity=sum(f.cyclomatic_complexity for f in analysis.function_list),
            token_count=sum(f.token_count for f in analysis.function_list),
        ))

        # --- Match functions ---
        matched_names: set = set()
        for fc_fn in funcs_by_file.get(filename, []):
            vcc_fn = find_function_by_name(fc_fn.name, vcc_functions)
            if vcc_fn is None or vcc_fn['name'] in matched_names:
                if vcc_fn is None:
                    logging.debug(
                        f"VCC {vcc_hash[:8]}: function '{fc_fn.name}' not found in {vcc_path}"
                    )
                continue
            matched_names.add(vcc_fn['name'])
            vcc_func_records.append(FunctionRecord(
                hash=vcc_hash, commit_label='VCC',
                name=vcc_fn['name'], filename=os.path.basename(vcc_path),
                num_lines_of_code=vcc_fn['nloc'], complexity=vcc_fn['complexity'],
                token_count=vcc_fn['token_count'], parameters=str(vcc_fn['parameters']),
                signature=vcc_fn['signature'], start_line=vcc_fn['start_line'],
                end_line=vcc_fn['end_line'], length=vcc_fn['length'],
                top_nesting_level=vcc_fn['top_nesting_level'],
                code=vcc_fn['code'], before_change='True',
            ))

        # --- Match hunks by content ---
        for fc_hunk in hunks_by_file.get(filename, []):
            fc_hunk_lines = fc_hunk.code.split('\n')
            match = find_hunk_in_content(fc_hunk_lines, vcc_lines)
            if match is None:
                logging.debug(
                    f"VCC {vcc_hash[:8]}: hunk '{fc_hunk.name}' not matched in {vcc_path}"
                )
                continue
            match_start, match_end = match

            # Extract context window around the match in VCC
            snippet, win_start, win_end = extract_context_window(
                content, match_start, match_end
            )
            nloc, complexity, tokens = lizard_snippet_metrics(vcc_path, snippet)
            vcc_hunk_records.append(HunkRecord(
                hash=vcc_hash, commit_label='VCC',
                name=f"hunk@{os.path.basename(vcc_path)}:{match_start}-{match_end}",
                filename=os.path.basename(vcc_path),
                num_lines_of_code=nloc, complexity=complexity, token_count=tokens,
                parameters='',
                signature=f"{os.path.basename(vcc_path)}:{win_start}-{win_end}",
                start_line=win_start, end_line=win_end,
                length=win_end - win_start + 1,
                top_nesting_level=0,
                code=snippet, before_change='True', node_type='hunk',
            ))

    return vcc_file_records, vcc_func_records, vcc_hunk_records


# ---------------------------------------------------------------------------
# Repo cloning and cache management
# ---------------------------------------------------------------------------

def _repo_slug(repo_url: str) -> str:
    owner = repo_url.rstrip('/').split('/')[-2]
    name  = repo_url.rstrip('/').split('/')[-1].replace('.git', '')
    return f"{owner}__{name}"


def build_repo_chunk_manifest(df: pd.DataFrame, num_chunks: int) -> dict:
    """
    Returns {repo_url: sorted list of chunk_ids that will process it}.
    Computed from the full (unfiltered) dataset so each chunk independently
    knows which peers also need a given repo.
    """
    df_assigned = assign_chunks(df, num_chunks)
    return (
        df_assigned.groupby('repo_url')['chunk_id']
        .apply(lambda x: sorted(x.unique().tolist()))
        .to_dict()
    )


def mark_done_and_maybe_delete(
    repo_url: str, cache_dir: str, chunk_id: int, expected_chunks: list
) -> None:
    """
    Write a done-marker for this chunk. If all expected chunks have written
    their marker, delete the repo from cache to free disk space.
    Markers live in {cache_dir}/.chunk_markers/{slug}/ to avoid touching
    the git working tree.
    """
    slug = _repo_slug(repo_url)
    marker_dir = os.path.join(cache_dir, '.chunk_markers', slug)
    os.makedirs(marker_dir, exist_ok=True)
    open(os.path.join(marker_dir, f"done_{chunk_id}"), 'w').close()

    done = {
        int(f.split('_')[1])
        for f in os.listdir(marker_dir)
        if f.startswith('done_')
    }
    if set(expected_chunks).issubset(done):
        repo_path = os.path.join(cache_dir, slug)
        if os.path.exists(repo_path):
            logging.info(f"  All chunks done with {slug} — removing from cache")
            shutil.rmtree(repo_path, ignore_errors=True)


def clone_or_get_repo(repo_url: str, cache_dir: str) -> Optional[str]:
    """
    Clone repo to cache_dir or return existing path.
    Uses a full clone (no --filter) so all commit, tree, and blob objects are present
    locally. This is required for offline diff operations (git diff-tree -p) on VSC
    batch compute nodes that block outbound internet after job start. Partial clones
    (blobless or treeless) require on-demand fetches during diff which fail on batch.
    """
    owner = repo_url.rstrip('/').split('/')[-2]
    name = repo_url.rstrip('/').split('/')[-1].replace('.git', '')
    local_path = os.path.join(cache_dir, f"{owner}__{name}")

    if os.path.exists(local_path):
        # Validate it's a proper git repo — a failed clone leaves a partial directory.
        try:
            repo = Repo(local_path)
            _ = repo.git_dir   # raises InvalidGitRepositoryError if corrupt
            logging.info(f"Using cached repo: {local_path}")
            # Best-effort ref update so VCCs on non-default branches are reachable.
            # Silently ignored on batch nodes without outbound internet.
            try:
                repo.git.fetch('--all', '--quiet')
            except Exception as e:
                logging.debug(f"fetch --all skipped: {e}")
            return local_path
        except Exception:
            logging.warning(f"Corrupt/partial clone at {local_path} — re-cloning")
            shutil.rmtree(local_path, ignore_errors=True)

    logging.info(f"Cloning {repo_url} -> {local_path}")
    os.makedirs(cache_dir, exist_ok=True)
    try:
        Repo.clone_from(
            repo_url, local_path,
            multi_options=[
                '--no-single-branch',   # fetch ALL remote branches, not just default
            ]
        )
        return local_path
    except Exception as e:
        logging.error(f"Clone failed for {repo_url}: {e}")
        # Clean up any partial clone directory so the next run retries cleanly.
        shutil.rmtree(local_path, ignore_errors=True)
        return None


# ---------------------------------------------------------------------------
# Worker function (runs in a subprocess — must be top-level for pickle)
# ---------------------------------------------------------------------------

def _worker(task: Dict) -> Dict:
    """
    Process one FC and all its linked VCCs.
    Called by ProcessPoolExecutor workers.
    All args and return values must be picklable (plain dicts/lists).
    """
    fc_hash = task['fc_hash']
    vcc_hashes = task['vcc_hashes']
    repo_path = task['repo_path']

    # Configure per-worker logging to stdout (file logging configured in main)
    logging.basicConfig(
        level=task.get('log_level', logging.INFO),
        format='%(asctime)s [%(process)d] %(levelname)s %(message)s',
    )

    result = {
        'files': [],
        'functions': [],
        'hunks': [],
        'stats': {
            'fc_hash': fc_hash,
            'fc_ok': False,
            'fc_has_functions': False,
            'fc_has_hunks': False,
            'vcc_total': len(vcc_hashes),
            'vcc_with_functions': 0,
            'vcc_with_hunks': 0,
            'vcc_nothing': 0,
            'errors': 0,
        }
    }

    try:
        repo = Repo(repo_path)
    except Exception as e:
        logging.error(f"Cannot open repo at {repo_path}: {e}")
        result['stats']['errors'] += 1
        return result

    # --- Process FC ---
    try:
        fc_files, fc_funcs, fc_hunks = process_fc_commit(fc_hash, repo_path)
        result['files'].extend([asdict(r) for r in fc_files])
        result['functions'].extend([asdict(r) for r in fc_funcs])
        result['hunks'].extend([asdict(r) for r in fc_hunks])
        result['stats']['fc_ok'] = True
        result['stats']['fc_has_functions'] = bool(fc_funcs)
        result['stats']['fc_has_hunks'] = bool(fc_hunks)
    except Exception as e:
        logging.error(f"FC {fc_hash[:8]} processing failed: {e}")
        result['stats']['errors'] += 1
        return result

    # --- Process each VCC ---
    for vcc_hash in vcc_hashes:
        try:
            vcc_files, vcc_funcs, vcc_hunks = process_vcc_commit(
                vcc_hash, fc_funcs, fc_hunks, fc_files, repo
            )
            result['files'].extend([asdict(r) for r in vcc_files])
            result['functions'].extend([asdict(r) for r in vcc_funcs])
            result['hunks'].extend([asdict(r) for r in vcc_hunks])

            has_funcs = bool(vcc_funcs)
            has_hunks = bool(vcc_hunks)
            if has_funcs:
                result['stats']['vcc_with_functions'] += 1
            if has_hunks:
                result['stats']['vcc_with_hunks'] += 1
            if not has_funcs and not has_hunks:
                result['stats']['vcc_nothing'] += 1
                logging.warning(
                    f"VCC {vcc_hash[:8]}: nothing extracted (FC={fc_hash[:8]})"
                )
        except Exception as e:
            logging.error(f"VCC {vcc_hash[:8]} failed (FC={fc_hash[:8]}): {e}")
            result['stats']['errors'] += 1

    return result


# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------

def save_outputs(
    all_files: List[Dict],
    all_funcs: List[Dict],
    all_hunks: List[Dict],
    output_dir: str,
    chunk_id: int = 0,
) -> Tuple[int, int, int]:
    """
    Write file_info_v2.csv, function_info_v2.csv, hunk_info_v2.csv.
    Returns (n_files, n_funcs, n_hunks) after dedup.
    """
    os.makedirs(output_dir, exist_ok=True)
    hunk_columns = function_columns + HUNK_EXTRA_COLS

    def _df(records: List[Dict], cols: List[str], dedup_keys: List[str]) -> pd.DataFrame:
        if not records:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame(records).reindex(columns=cols, fill_value='')
        return df.drop_duplicates(subset=dedup_keys)

    file_df = _df(all_files, file_columns, ['hash', 'filename', 'commit_label'])
    func_df = _df(all_funcs, function_columns, ['hash', 'filename', 'name', 'before_change'])
    hunk_df = _df(all_hunks, hunk_columns, ['hash', 'filename', 'name', 'before_change'])

    file_df.to_csv(os.path.join(output_dir, f'file_info_v2_chunk{chunk_id}.csv'), index=False)
    func_df.to_csv(os.path.join(output_dir, f'function_info_v2_chunk{chunk_id}.csv'), index=False)
    hunk_df.to_csv(os.path.join(output_dir, f'hunk_info_v2_chunk{chunk_id}.csv'), index=False)

    return len(file_df), len(func_df), len(hunk_df)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_repo(
    pairs_df: pd.DataFrame,
    repo_url: str,
    repo_path: str,
    output_dir: str,
    workers: int,
) -> Dict:
    """Process all FC-VCC pairs for one repo using a process pool."""

    # Build task list: one task per unique FC hash
    tasks = []
    for fc_hash, group in pairs_df.groupby('fc_hash'):
        vcc_hashes = group['vcc_hash'].tolist()
        tasks.append({
            'fc_hash': fc_hash,
            'vcc_hashes': vcc_hashes,
            'repo_path': repo_path,
            'log_level': logging.getLogger().level,
        })

    total_stats = {
        'total_tasks': len(tasks),
        'fc_ok': 0,
        'fc_has_functions': 0,
        'fc_has_hunks': 0,
        'vcc_total': 0,
        'vcc_with_functions': 0,
        'vcc_with_hunks': 0,
        'vcc_nothing': 0,
        'errors': 0,
    }

    all_files, all_funcs, all_hunks = [], [], []

    effective_workers = min(workers, len(tasks))
    logging.info(f"Dispatching {len(tasks)} FC tasks across {effective_workers} workers")

    with ProcessPoolExecutor(max_workers=effective_workers) as pool:
        futures = {pool.submit(_worker, t): t['fc_hash'] for t in tasks}
        done = 0
        for future in as_completed(futures):
            fc_hash = futures[future]
            done += 1
            try:
                result = future.result()
                all_files.extend(result['files'])
                all_funcs.extend(result['functions'])
                all_hunks.extend(result['hunks'])
                s = result['stats']
                total_stats['fc_ok'] += int(s['fc_ok'])
                total_stats['fc_has_functions'] += int(s['fc_has_functions'])
                total_stats['fc_has_hunks'] += int(s['fc_has_hunks'])
                total_stats['vcc_total'] += s['vcc_total']
                total_stats['vcc_with_functions'] += s['vcc_with_functions']
                total_stats['vcc_with_hunks'] += s['vcc_with_hunks']
                total_stats['vcc_nothing'] += s['vcc_nothing']
                total_stats['errors'] += s['errors']
            except Exception as e:
                logging.error(f"Future for FC {fc_hash[:8]} raised: {e}")
                total_stats['errors'] += 1

            if done % 10 == 0 or done == len(tasks):
                logging.info(
                    f"Progress: {done}/{len(tasks)} FC groups done "
                    f"| files={len(all_files)} funcs={len(all_funcs)} hunks={len(all_hunks)}"
                )

    n_files, n_funcs, n_hunks = save_outputs(all_files, all_funcs, all_hunks, output_dir)
    total_stats['saved_files'] = n_files
    total_stats['saved_functions'] = n_funcs
    total_stats['saved_hunks'] = n_hunks
    return total_stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Chunking: assign repos/FC-groups to job array slots
# ---------------------------------------------------------------------------

LARGE_REPO_THRESHOLD = 50  # repos with more pairs than this get split across chunks


def assign_chunks(df: pd.DataFrame, num_chunks: int) -> pd.DataFrame:
    """
    Assign each (repo_url, fc_hash) group to a chunk index.

    Strategy:
      - Small repos (≤ LARGE_REPO_THRESHOLD pairs): whole repo → one chunk
        using hash(repo_url) % num_chunks. No repo is ever split, so each
        job clones only its assigned repos — no clone contention.
      - Large repos (> LARGE_REPO_THRESHOLD pairs): split by fc_hash across
        chunks using hash(fc_hash) % num_chunks, balancing their load.

    Returns df with a new 'chunk_id' column.
    """
    repo_sizes = df.groupby('repo_url')['fc_hash'].nunique()

    def _chunk(row):
        repo_url = row['repo_url']
        fc_hash  = row['fc_hash']
        n_fcs    = repo_sizes[repo_url]
        if n_fcs > LARGE_REPO_THRESHOLD:
            # Split large repos by fc_hash
            return int(fc_hash, 16) % num_chunks
        else:
            # Keep small repos whole in one chunk.
            # Use MD5 (deterministic across processes) instead of hash() which is
            # randomised per-process via PYTHONHASHSEED, causing repos to be missed
            # when multiple parallel workers independently compute chunk assignments.
            return int(hashlib.md5(repo_url.encode()).hexdigest(), 16) % num_chunks

    df = df.copy()
    df['chunk_id'] = df.apply(_chunk, axis=1)
    return df


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_level: str, log_dir: str, chunk_id: int, job_id: str = ''):
    """
    Configure logging to both console and a per-chunk log file.
    File: logs/extraction_{job_id}_{chunk_id}.log
    """
    os.makedirs(log_dir, exist_ok=True)
    suffix = f"{job_id}_{chunk_id}" if job_id else str(chunk_id)
    log_file = os.path.join(log_dir, f"extraction_{suffix}.log")

    fmt = '%(asctime)s [chunk-%(chunk_id)s] %(levelname)s %(message)s'

    class ChunkFilter(logging.Filter):
        def filter(self, record):
            record.chunk_id = chunk_id
            return True

    root = logging.getLogger()
    root.setLevel(getattr(logging, log_level))
    root.filters.clear()
    root.handlers.clear()

    fh = logging.FileHandler(log_file, mode='a')
    fh.setFormatter(logging.Formatter(fmt))
    fh.addFilter(ChunkFilter())

    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter(fmt))
    ch.addFilter(ChunkFilter())

    root.addHandler(fh)
    root.addHandler(ch)

    logging.info(f"Logging to {log_file}")
    return log_file


# ---------------------------------------------------------------------------
# Progress checkpoint (written periodically so VSC jobs can be monitored)
# ---------------------------------------------------------------------------

def write_checkpoint(output_dir: str, chunk_id: int, done: int, total: int,
                     n_files: int, n_funcs: int, n_hunks: int, stats: Dict):
    """Write a JSON checkpoint file for external monitoring."""
    checkpoint = {
        'chunk_id': chunk_id,
        'fc_groups_done': done,
        'fc_groups_total': total,
        'pct_complete': round(done / total * 100, 1) if total else 0,
        'records': {'files': n_files, 'functions': n_funcs, 'hunks': n_hunks},
        'coverage': {
            'vcc_total': stats.get('vcc_total', 0),
            'vcc_with_functions': stats.get('vcc_with_functions', 0),
            'vcc_with_hunks': stats.get('vcc_with_hunks', 0),
            'vcc_nothing': stats.get('vcc_nothing', 0),
        },
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
    }
    path = os.path.join(output_dir, f'checkpoint_chunk{chunk_id}.json')
    with open(path, 'w') as f:
        import json
        json.dump(checkpoint, f, indent=2)


# ---------------------------------------------------------------------------
# run_repo — updated with checkpointing and richer logging
# ---------------------------------------------------------------------------

def run_repo(
    pairs_df: pd.DataFrame,
    repo_url: str,
    repo_path: str,
    output_dir: str,
    workers: int,
    chunk_id: int = 0,
    cumulative_stats: Optional[Dict] = None,
) -> Dict:
    """Process all FC-VCC pairs for one repo using a process pool."""

    tasks = []
    for fc_hash, group in pairs_df.groupby('fc_hash'):
        tasks.append({
            'fc_hash': fc_hash,
            'vcc_hashes': group['vcc_hash'].tolist(),
            'repo_path': repo_path,
            'log_level': logging.getLogger().level,
        })

    repo_stats = {
        'repo_url': repo_url,
        'total_tasks': len(tasks),
        'fc_ok': 0, 'fc_has_functions': 0, 'fc_has_hunks': 0,
        'vcc_total': 0, 'vcc_with_functions': 0,
        'vcc_with_hunks': 0, 'vcc_nothing': 0, 'errors': 0,
    }

    all_files, all_funcs, all_hunks = [], [], []
    effective_workers = min(workers, len(tasks))

    logging.info(
        f"Repo {repo_url}: {len(tasks)} FC groups, {pairs_df['vcc_hash'].nunique()} unique VCCs, "
        f"{effective_workers} workers"
    )

    with ProcessPoolExecutor(max_workers=effective_workers) as pool:
        futures = {pool.submit(_worker, t): t['fc_hash'] for t in tasks}
        done = 0
        repo_t0 = time.time()

        for future in as_completed(futures):
            fc_hash = futures[future]
            done += 1
            try:
                result = future.result()
                all_files.extend(result['files'])
                all_funcs.extend(result['functions'])
                all_hunks.extend(result['hunks'])
                s = result['stats']
                repo_stats['fc_ok']             += int(s['fc_ok'])
                repo_stats['fc_has_functions']  += int(s['fc_has_functions'])
                repo_stats['fc_has_hunks']      += int(s['fc_has_hunks'])
                repo_stats['vcc_total']         += s['vcc_total']
                repo_stats['vcc_with_functions']+= s['vcc_with_functions']
                repo_stats['vcc_with_hunks']    += s['vcc_with_hunks']
                repo_stats['vcc_nothing']       += s['vcc_nothing']
                repo_stats['errors']            += s['errors']
            except Exception as e:
                logging.error(f"FC {fc_hash[:8]} future raised: {e}")
                repo_stats['errors'] += 1

            # Progress log every 10 FC groups
            if done % 10 == 0 or done == len(tasks):
                elapsed = time.time() - repo_t0
                vt = repo_stats['vcc_total']
                fn_pct = repo_stats['vcc_with_functions'] / vt * 100 if vt else 0
                hk_pct = repo_stats['vcc_with_hunks']     / vt * 100 if vt else 0
                ok_pct = (vt - repo_stats['vcc_nothing']) / vt * 100 if vt else 0
                logging.info(
                    f"  [{done:>4}/{len(tasks)}] "
                    f"files={len(all_files):>5} funcs={len(all_funcs):>5} hunks={len(all_hunks):>4} | "
                    f"VCC coverage: fn={fn_pct:.0f}% hk={hk_pct:.0f}% total={ok_pct:.0f}% | "
                    f"elapsed={elapsed:.0f}s"
                )

    # Merge with cumulative stats for checkpoint
    merged_stats = dict(repo_stats)
    if cumulative_stats:
        for k in ('vcc_total', 'vcc_with_functions', 'vcc_with_hunks', 'vcc_nothing', 'errors'):
            merged_stats[k] = merged_stats.get(k, 0) + cumulative_stats.get(k, 0)

    write_checkpoint(output_dir, chunk_id, done, len(tasks),
                     len(all_files), len(all_funcs), len(all_hunks), merged_stats)

    return repo_stats, all_files, all_funcs, all_hunks


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="FC-anchored function/file/hunk extraction v2 (multiprocess, job-array ready)"
    )
    p.add_argument('--data-file', default='data/processed/cve_fc_vcc_mapping.csv')
    p.add_argument('--output-dir', default='data_new/processed_v2')
    p.add_argument('--log-dir', default='logs')
    p.add_argument('--repo-cache', default='/tmp/icvulpp_repo_cache')
    p.add_argument('--repo-url', help='Filter to a single repo URL (smoke test / debug)')
    p.add_argument('--limit-pairs', type=int, default=0,
                   help='Limit (fc,vcc) pairs processed (0=all)')
    p.add_argument('--workers', type=int, default=4,
                   help='Parallel worker processes per job (VSC: 8)')
    # Job array support
    p.add_argument('--chunk-id', type=int, default=0,
                   help='This job\'s chunk index (SLURM_ARRAY_TASK_ID)')
    p.add_argument('--num-chunks', type=int, default=1,
                   help='Total number of chunks (SLURM array size)')
    p.add_argument('--job-id', default='',
                   help='SLURM job ID for log file naming (SLURM_ARRAY_JOB_ID)')
    # Convenience
    p.add_argument('--smoke-test', action='store_true',
                   help='Shorthand: tensorflow + 20 pairs + 4 workers')
    p.add_argument('--log-level', default='INFO',
                   choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    return p.parse_args()


def main():
    args = parse_args()

    if args.smoke_test:
        if not args.repo_url:
            args.repo_url = 'https://github.com/tensorflow/tensorflow'
        if args.limit_pairs == 0:
            args.limit_pairs = 20

    setup_logging(args.log_level, args.log_dir, args.chunk_id, args.job_id)

    logging.info("=" * 60)
    logging.info("Function/File/Hunk Extraction v2")
    logging.info(f"  chunk_id   : {args.chunk_id} / {args.num_chunks - 1}")
    logging.info(f"  workers    : {args.workers}")
    logging.info(f"  data_file  : {args.data_file}")
    logging.info(f"  output_dir : {args.output_dir}")
    logging.info(f"  repo_cache : {args.repo_cache}")
    logging.info("=" * 60)

    # Load and normalise mapping
    df = pd.read_csv(args.data_file)

    def parse_vcc(val):
        if pd.isna(val):
            return []
        if isinstance(val, str) and val.startswith('['):
            try:
                return ast.literal_eval(val)
            except Exception:
                return []
        return [str(val)] if val else []

    df['vcc_hash'] = df['vcc_hash'].apply(parse_vcc)
    df = df.explode('vcc_hash').dropna(subset=['vcc_hash'])
    df = df[df['vcc_hash'].str.strip().str.len() == 40]
    df = df.drop_duplicates(subset=['repo_url', 'fc_hash', 'vcc_hash'])

    logging.info(f"Total pairs loaded: {len(df)} across {df['repo_url'].nunique()} repos")

    # Skip linux kernel and mirrors
    before_skip = len(df)
    df = df[~df['repo_url'].isin(SKIP_REPOS)]
    skipped = before_skip - len(df)
    if skipped:
        logging.info(f"Skipped {skipped} pairs from linux kernel repos (no SDLC data on GitHub)")

    # Filter to single repo (smoke test / debug)
    if args.repo_url:
        slug = args.repo_url.rstrip('/').replace('https://github.com/', '').replace('.git', '')
        df = df[df['repo_url'].str.contains(slug, case=False, na=False)]
        logging.info(f"Filtered to '{slug}': {len(df)} pairs")

    if args.limit_pairs > 0:
        df = df.head(args.limit_pairs)
        logging.info(f"Limited to {args.limit_pairs} pairs")

    # Build repo→chunks manifest BEFORE filtering so each chunk knows which
    # peers also need a repo (used for cache deletion after all chunks finish).
    repo_chunk_manifest: dict = {}
    if args.num_chunks > 1 and not args.repo_url:
        repo_chunk_manifest = build_repo_chunk_manifest(df, args.num_chunks)

    # Assign chunks and filter to this job's slice
    if args.num_chunks > 1:
        df = assign_chunks(df, args.num_chunks)
        before = len(df)
        df = df[df['chunk_id'] == args.chunk_id]
        logging.info(
            f"Chunk {args.chunk_id}/{args.num_chunks}: "
            f"{len(df)} pairs ({len(df)/before*100:.1f}% of total) "
            f"across {df['repo_url'].nunique()} repos"
        )

    if df.empty:
        logging.warning("No pairs assigned to this chunk — exiting cleanly.")
        sys.exit(0)

    os.makedirs(args.output_dir, exist_ok=True)

    # Process repos
    chunk_files, chunk_funcs, chunk_hunks = [], [], []
    cumulative = {}
    job_t0 = time.time()

    repos = df['repo_url'].unique()
    for i, repo_url in enumerate(repos, 1):
        repo_df = df[df['repo_url'] == repo_url]
        logging.info(f"\n{'='*60}")
        logging.info(f"[{i}/{len(repos)}] {repo_url}  ({len(repo_df)} pairs)")

        repo_path = clone_or_get_repo(repo_url, args.repo_cache)
        if not repo_path:
            logging.error(f"Skipping {repo_url}: clone failed")
            continue

        t0 = time.time()
        repo_stats, r_files, r_funcs, r_hunks = run_repo(
            repo_df, repo_url, repo_path, args.output_dir,
            args.workers, args.chunk_id, cumulative
        )
        elapsed = time.time() - t0

        chunk_files.extend(r_files)
        chunk_funcs.extend(r_funcs)
        chunk_hunks.extend(r_hunks)

        # Update cumulative for checkpoint
        for k in ('vcc_total', 'vcc_with_functions', 'vcc_with_hunks', 'vcc_nothing', 'errors'):
            cumulative[k] = cumulative.get(k, 0) + repo_stats.get(k, 0)

        vt = repo_stats['vcc_total']
        fn_cov = repo_stats['vcc_with_functions'] / vt * 100 if vt else 0
        ok_cov = (vt - repo_stats['vcc_nothing']) / vt * 100 if vt else 0
        logging.info(
            f"  Done in {elapsed:.1f}s | "
            f"fn_cov={fn_cov:.1f}% total_cov={ok_cov:.1f}% | "
            f"errors={repo_stats['errors']}"
        )

        # Delete repo from cache once all chunks that need it are done.
        if repo_chunk_manifest and repo_path:
            expected = repo_chunk_manifest.get(repo_url, [args.chunk_id])
            mark_done_and_maybe_delete(repo_url, args.repo_cache, args.chunk_id, expected)

    # Save per-chunk outputs
    n_files, n_funcs, n_hunks = save_outputs(
        chunk_files, chunk_funcs, chunk_hunks, args.output_dir, args.chunk_id
    )

    job_elapsed = time.time() - job_t0
    vt = cumulative.get('vcc_total', 0)
    logging.info("\n" + "=" * 60)
    logging.info("CHUNK COMPLETE")
    logging.info(f"  Total elapsed      : {job_elapsed:.1f}s")
    logging.info(f"  Saved file records : {n_files}")
    logging.info(f"  Saved func records : {n_funcs}")
    logging.info(f"  Saved hunk records : {n_hunks}")
    if vt:
        logging.info(f"  VCC fn coverage    : {cumulative['vcc_with_functions']/vt*100:.1f}%")
        logging.info(f"  VCC total coverage : {(vt-cumulative['vcc_nothing'])/vt*100:.1f}%")
        logging.info(f"  VCC nothing        : {cumulative['vcc_nothing']} / {vt}")
    logging.info(f"  Errors             : {cumulative.get('errors', 0)}")
    logging.info("=" * 60)


if __name__ == '__main__':
    main()
