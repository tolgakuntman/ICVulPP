#!/usr/bin/env python3
"""
FC-Anchored Function, File & Hunk Extraction Pipeline (v4)

Changes vs v3:
  1. VCC gets its own function_change_type (MOST IMPORTANT FIX):
       Instead of inheriting the FC record's change type, v4 runs pydriller on the
       VCC commit itself for each file, computes (methods_before, methods_after)
       from the VCC diff, then classifies:
         MODIFY  : function name in both before_names and after_names
         ADD     : function name only in after_names
         DELETE  : function name only in before_names with no fuzzy rename match
         RENAME  : fuzzy match found between before/after names via detect_renames
         REFACTOR: num_method_changed > 5 (large structural commit, e.g. refactor)
         MODIFY  : function exists in VCC snapshot but is NOT in the VCC diff at all
                   (indirect/context case — the vulnerable code existed at VCC time,
                    it just wasn't the direct target of that commit)
       A (vcc_hash, filename) → (before_names, after_names) cache avoids re-running
       pydriller for the same VCC commit+file combination.

  2. matched_names keyed by (filename, name) not just name:
       Prevents false deduplication when two different files have functions with
       the same name.

  3. WARNING log + vcc_functions_missing counter:
       When all fallbacks fail and a VCC function node cannot be found, the log
       level is raised from DEBUG to WARNING and a per-worker stats counter
       vcc_functions_missing is tracked and reported in the per-FC summary.

  4. VCC-side file deletion fallback to parent commit:
       When get_file_content_at_commit returns None/empty for the VCC hash, retry
       with vcc_hash + "^" (the VCC's parent commit). This handles the case where
       the VCC commit itself deleted the file (the vulnerable code was in the
       version just before that deletion). One level of fallback only.

  5. Output directory: data_new/processed_v4/
       Outputs: file_info_v4.csv, function_info_v4.csv, hunk_info_v4.csv

  6. Optimization: only load needed columns from CVE pair CSV.
       pd.read_csv only loads repo_url, fc_hash, vcc_hash columns to reduce
       memory for large input files.

Taxonomy of function_change_type (for both FC and VCC records):
  ADD     : function appears only in methods_after
  MODIFY  : function appears in both methods_before and methods_after, OR exists
            in the commit snapshot but not in the diff (indirect/context)
  DELETE  : function appears only in methods_before with no fuzzy rename match
  RENAME  : before-side name fuzzy-matches an after-side name >= FUZZY_MATCH_THRESHOLD
            (both old and new name records are marked RENAME)
  REFACTOR: commit changed more than 5 methods in this file (large structural change)

Preserved from v3:
  - Enhanced VCC function matching: lower fuzzy threshold fallback (0.4 vs 0.7)
  - Cross-file search: when function not found in expected file, scan all C/C++ files
    in the VCC tree (capped at MAX_CROSS_SEARCH_FILES to avoid huge repos)
  - Cross-file rename recovery: when the FC file cannot be resolved at VCC time
    (file renamed/moved between VCC and FC), search all files the VCC commit
    modified for functions matching the FC function name (exact + fuzzy).
    Catches cases like conv_grad_ops.cc -> conv_grad_shape_utils.cc renames.
  - VCC hunk fallback: when no function match at all, extract code around the FC
    function's location in the VCC file (content match → line number → file top)
  - Header hunk: for .h/.hpp files where Lizard finds no functions, emit whole file
    content (capped at 200 lines) as a hunk record
  - Full multiprocessing architecture (ProcessPoolExecutor, one task = one FC + all VCCs)
  - Chunking, resume support, checkpointing

Outputs:
  file_info_v4.csv     — file-level records for FC and VCC (matches file_columns schema)
  function_info_v4.csv — function-level records (matches function_columns schema)
  hunk_info_v4.csv     — hunk-level records, same schema as function_info + node_type='hunk'
                         used when a file has no functions (macros, typedefs, global vars)

Multiprocessing:
  - Task unit: one FC hash + all its linked VCCs
  - ProcessPoolExecutor(max_workers) — each worker creates its own Repo object
  - Safe for concurrent reads from the same git repo directory
  - Tuned for 8 cores / 8 GB RAM on VSC (use --workers 8)

Usage:
  # Smoke test (tensorflow, 20 pairs, 4 workers):
  python src/function_extraction_v4.py \\
      --smoke-test \\
      --repo-cache /tmp/repo_cache \\
      --output-dir data_new/processed_v4 \\
      --workers 4

  # Single repo, all pairs:
  python src/function_extraction_v4.py \\
      --repo-url https://github.com/tensorflow/tensorflow \\
      --repo-cache /scratch/repo_cache \\
      --output-dir data_new/processed_v4 \\
      --workers 8

  # All repos (VSC job):
  python src/function_extraction_v4.py \\
      --repo-cache /scratch/repo_cache \\
      --output-dir data_new/processed_v4 \\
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

def _unqualified(name: str) -> str:
    """Return the unqualified function name (part after last ::)."""
    return name.split("::")[-1] if "::" in name else name
FUZZY_MATCH_THRESHOLD = 0.7     # min SequenceMatcher ratio to accept a function rename
_SHA_RE = re.compile(r'^[0-9a-f]{40}$')
def _is_sha(s: str) -> bool:
    """Return True iff s is a full 40-char git SHA (not a file path)."""
    return bool(_SHA_RE.match(s))
FUZZY_THRESHOLD_LOW = 0.4       # v4: lower fallback threshold before cross-file search
HUNK_CONTEXT_LINES = 10         # lines before/after the changed block to include
HUNK_GROUP_GAP = 5              # merge deleted line groups within this many lines
HUNK_CONTENT_MATCH_THRESHOLD = 0.5  # min ratio for content-match in VCC file
MAX_CROSS_SEARCH_FILES = 200    # v4: max files to scan in cross-file search
REFACTOR_METHOD_THRESHOLD = 5   # v4: VCC commits touching >5 methods are classed REFACTOR
CROSS_FILE_FUZZY_THRESHOLD = 0.6  # threshold for cross-file function name matching on renames
RENAME_SPLIT_THRESHOLD = 0.85    # Fix 2: below this, split RENAME into DELETE+ADD

# Repos to skip: linux kernel and its mirrors.
# Maintained via email/mailing-list; no GitHub issues/PRs → no useful SDLC data.
# Also the largest repo in the dataset (2,395 pairs) with blobless clone issues.
SKIP_REPOS = {
    'https://github.com/torvalds/linux',
    'https://github.com/mjg59/linux',
    'https://github.com/gregkh/linux',
    'https://github.com/ruscur/linux',
}

# Fix 5: extraction_method is metadata-only, appended after function_columns
FUNC_EXTRA_COLS = ['extraction_method']
# hunk_columns = function_columns + ['extraction_method', 'node_type']
HUNK_EXTRA_COLS = ['extraction_method', 'node_type']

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
    before_change: str              # 'True' or 'False'
    function_change_type: str       # ADD, MODIFY, DELETE, RENAME, REFACTOR
    extraction_method: str = ''     # Fix 5: fc_anchored, cross_file, fallback (metadata only)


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
    function_change_type: str   # ADD, MODIFY, DELETE, RENAME, REFACTOR
    extraction_method: str = '' # Fix 5: fc_anchored, cross_file, fallback (metadata only)
    node_type: str = 'hunk'    # always 'hunk'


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
        ratio = SequenceMatcher(None, _unqualified(target_name), _unqualified(fn['name'])).ratio()
        if ratio > best_ratio:
            best_ratio, best_fn = ratio, fn

    if best_ratio >= threshold and best_fn is not None:
        return best_fn
    return None


def find_function_by_name_v4(
    target_name: str,
    candidates: List[Dict],
) -> Tuple[Optional[Dict], str]:
    """
    Enhanced VCC function lookup (v4).
    Returns (match, strategy): strategy is 'exact', 'fuzzy_high', 'fuzzy_low', or 'none'.
    """
    for fn in candidates:
        if fn['name'] == target_name:
            return fn, 'exact'

    best_ratio, best_fn = 0.0, None
    for fn in candidates:
        ratio = SequenceMatcher(None, _unqualified(target_name), _unqualified(fn['name'])).ratio()
        if ratio > best_ratio:
            best_ratio, best_fn = ratio, fn

    if best_ratio >= FUZZY_MATCH_THRESHOLD and best_fn is not None:
        return best_fn, 'fuzzy_high'

    if best_ratio >= FUZZY_THRESHOLD_LOW and best_fn is not None:
        return best_fn, 'fuzzy_low'

    return None, 'none'


def cross_file_search(
    target_name: str,
    repo: Repo,
    vcc_hash: str,
    exclude_path: str,
) -> Tuple[Optional[Dict], Optional[str]]:
    """
    Search all C/C++ files in the VCC tree for a function named target_name.
    Returns (function_dict, file_path) or (None, None).
    Caps at MAX_CROSS_SEARCH_FILES; for large repos narrows by basename first.
    """
    try:
        all_paths = repo.git.ls_tree('-r', '--name-only', vcc_hash).splitlines()
    except GitCommandError:
        return None, None

    c_paths = [
        p for p in all_paths
        if is_c_cpp(p) and p != exclude_path and os.path.basename(p) != exclude_path
    ]

    if len(c_paths) > MAX_CROSS_SEARCH_FILES:
        target_base = os.path.splitext(os.path.basename(exclude_path))[0]
        c_paths = [
            p for p in c_paths
            if target_base.lower() in os.path.basename(p).lower()
        ] + c_paths[:50]

    for path in c_paths:
        content = get_file_content_at_commit(repo, vcc_hash, path)
        if not content:
            continue
        functions = parse_functions_from_source(path, content)
        fn, strategy = find_function_by_name_v4(target_name, functions)
        if fn is not None:
            return fn, path

    return None, None


def extract_vcc_hunk_from_fc_reference(
    repo: Repo,
    vcc_hash: str,
    vcc_path: str,
    fc_function_code: str,
    fc_start_line: int,
    fc_end_line: int,
    function_change_type: str,
) -> Optional[HunkRecord]:
    """
    When VCC function match fails entirely, emit a hunk from the VCC file
    using the FC function as a reference point.
    Strategy: content match → FC line numbers → first N lines of file.
    """
    content = get_file_content_at_commit(repo, vcc_hash, vcc_path)
    if not content:
        return None

    vcc_lines = content.split('\n')
    basename = os.path.basename(vcc_path)

    # Strategy 1: content matching
    if fc_function_code.strip():
        match = find_hunk_in_content(fc_function_code.split('\n'), vcc_lines, threshold=0.3)
        if match:
            match_start, match_end = match
            snippet, win_start, win_end = extract_context_window(content, match_start, match_end)
            nloc, complexity, tokens = lizard_snippet_metrics(vcc_path, snippet)
            return HunkRecord(
                hash=vcc_hash, commit_label='VCC',
                name=f"hunk@{basename}:{match_start}-{match_end}",
                filename=basename,
                num_lines_of_code=nloc, complexity=complexity, token_count=tokens,
                parameters='', signature=f"{basename}:{win_start}-{win_end}",
                start_line=win_start, end_line=win_end, length=win_end - win_start + 1,
                top_nesting_level=0, code=snippet, before_change='True',
                function_change_type=function_change_type, node_type='hunk',
            )

    # Strategy 2: use FC line numbers clamped to VCC file length
    total = len(vcc_lines)
    if fc_start_line <= total:
        clamp_end = min(fc_end_line, total)
        snippet, win_start, win_end = extract_context_window(content, fc_start_line, clamp_end)
        if snippet.strip():
            nloc, complexity, tokens = lizard_snippet_metrics(vcc_path, snippet)
            return HunkRecord(
                hash=vcc_hash, commit_label='VCC',
                name=f"hunk@{basename}:{fc_start_line}-{clamp_end}",
                filename=basename,
                num_lines_of_code=nloc, complexity=complexity, token_count=tokens,
                parameters='', signature=f"{basename}:{win_start}-{win_end}",
                start_line=win_start, end_line=win_end, length=win_end - win_start + 1,
                top_nesting_level=0, code=snippet, before_change='True',
                function_change_type=function_change_type, node_type='hunk',
            )

    # Strategy 3: first HUNK_CONTEXT_LINES * 2 lines of the file
    fallback_end = min(HUNK_CONTEXT_LINES * 2, total)
    snippet = '\n'.join(vcc_lines[:fallback_end])
    if snippet.strip():
        nloc, complexity, tokens = lizard_snippet_metrics(vcc_path, snippet)
        return HunkRecord(
            hash=vcc_hash, commit_label='VCC',
            name=f"hunk@{basename}:1-{fallback_end}",
            filename=basename,
            num_lines_of_code=nloc, complexity=complexity, token_count=tokens,
            parameters='', signature=f"{basename}:1-{fallback_end}",
            start_line=1, end_line=fallback_end, length=fallback_end,
            top_nesting_level=0, code=snippet, before_change='True',
            function_change_type=function_change_type, node_type='hunk',
        )
    return None


def extract_header_hunk(
    repo: Repo,
    vcc_hash: str,
    vcc_path: str,
    function_change_type: str,
) -> Optional[HunkRecord]:
    """
    For .h/.hpp files where Lizard finds no functions: emit the whole file
    content as a hunk (capped at 200 lines).
    """
    content = get_file_content_at_commit(repo, vcc_hash, vcc_path)
    if not content or not content.strip():
        return None
    lines = content.split('\n')
    cap = min(len(lines), 200)
    snippet = '\n'.join(lines[:cap])
    nloc, complexity, tokens = lizard_snippet_metrics(vcc_path, snippet)
    basename = os.path.basename(vcc_path)
    return HunkRecord(
        hash=vcc_hash, commit_label='VCC',
        name=f"hunk@{basename}:1-{cap}",
        filename=basename,
        num_lines_of_code=nloc, complexity=complexity, token_count=tokens,
        parameters='', signature=f"{basename}:1-{cap}",
        start_line=1, end_line=cap, length=cap,
        top_nesting_level=0, code=snippet, before_change='True',
        function_change_type=function_change_type, node_type='hunk',
    )


def detect_renames(
    only_before: set,
    only_after: set,
    threshold: float = FUZZY_MATCH_THRESHOLD,
) -> Dict[str, str]:
    """
    Pair before-only names with after-only names by fuzzy match to detect renames.
    Returns {before_name: after_name} for confirmed rename pairs.
    Each name is used at most once (greedy best-first matching, sorted for determinism).
    """
    renames: Dict[str, str] = {}
    used_after: set = set()
    for b_name in sorted(only_before):
        best_ratio, best_match = 0.0, None
        for a_name in only_after:
            if a_name in used_after:
                continue
            ratio = SequenceMatcher(None, _unqualified(b_name), _unqualified(a_name)).ratio()
            if ratio > best_ratio:
                best_ratio, best_match = ratio, a_name
        if best_ratio >= threshold and best_match is not None:
            renames[b_name] = best_match
            used_after.add(best_match)
    return renames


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
    All hunks get function_change_type='MODIFY'.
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
                function_change_type='MODIFY',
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
    Process an FC commit with pydriller + hunk fallback.
    Classifies each function record with function_change_type: ADD, MODIFY, DELETE, RENAME.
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

                # --- Classify function change types ---
                before_names   = {m.name for m in methods_before}
                after_names    = {m.name for m in methods_after}
                common_names   = before_names & after_names
                only_before    = before_names - after_names
                only_after     = after_names  - before_names
                renames        = detect_renames(only_before, only_after)
                rename_targets = set(renames.values())

                # Fix 1: Build set of ALL function names in parent commit for this file.
                # A function in after_names but also present in the parent is MODIFY, not ADD.
                parent_all_names: set = set()
                if f.source_code_before:
                    parent_fns = parse_functions_from_source(f.filename, f.source_code_before)
                    parent_all_names = {fn['name'] for fn in parent_fns}

                def _fc_change_type(name: str, is_before: bool) -> str:
                    if name in common_names:
                        return 'MODIFY'
                    if is_before:
                        return 'RENAME' if name in renames else 'DELETE'
                    else:
                        if name in rename_targets:
                            return 'RENAME'
                        # Fix 1: function existed in parent → MODIFY, not ADD
                        if name in parent_all_names:
                            return 'MODIFY'
                        return 'ADD'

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
                        function_change_type=_fc_change_type(m.name, is_before=True),
                        extraction_method='fc_anchored',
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
                        function_change_type=_fc_change_type(m.name, is_before=False),
                        extraction_method='fc_anchored',
                    ))

                # --- Hunk fallback: only when NO functions found for this file ---
                if not methods_before and not methods_after:
                    hunk_records.extend(extract_fc_hunks(f, fc_hash))

    except Exception as e:
        logging.error(f"FC processing failed for {fc_hash}: {e}")

    return file_records, func_records, hunk_records


# ---------------------------------------------------------------------------
# VCC change type classification (v4: from VCC's own diff, not inherited)
# ---------------------------------------------------------------------------

def _get_vcc_diff_names(
    repo_path: str,
    vcc_hash: str,
    filename: str,
    vcc_diff_cache: Dict[Tuple[str, str], Tuple[set, set]],
) -> Tuple[set, set]:
    """
    Get (before_names, after_names) for the given file as seen in the VCC commit's diff.
    Uses a cache keyed by (vcc_hash, filename) to avoid redundant pydriller traversals.

    Returns (before_names, after_names) — sets of function names touched by the VCC commit.
    Returns (set(), set()) if pydriller fails or the file is not in the VCC diff.
    """
    cache_key = (vcc_hash, filename)
    if cache_key in vcc_diff_cache:
        return vcc_diff_cache[cache_key]

    before_names: set = set()
    after_names: set = set()

    try:
        for commit in _pydriller_traverse(repo_path, vcc_hash):
            for f in commit.modified_files:
                # Match by basename since filenames may include paths or not
                if os.path.basename(f.filename) != os.path.basename(filename):
                    continue
                try:
                    methods_after, methods_before = changed_methods_both(f)
                    before_names = {m.name for m in methods_before}
                    after_names  = {m.name for m in methods_after}
                except Exception:
                    pass
                break  # found the matching file
    except Exception as e:
        logging.debug(f"VCC diff lookup failed for {vcc_hash[:8]}:{filename}: {e}")

    vcc_diff_cache[cache_key] = (before_names, after_names)
    return before_names, after_names


# ---------------------------------------------------------------------------
# Cross-file VCC matching: find FC functions in VCC diff when file was renamed
# ---------------------------------------------------------------------------

# Cache type: vcc_hash -> list of (filepath, old_path, filename, modified_file_obj)
_VCC_ALL_FILES_CACHE: Dict[str, List[Dict]] = {}


def _get_vcc_diff_modified_files(
    repo_path: str,
    vcc_hash: str,
) -> List[Dict]:
    """
    Get ALL C/C++ files modified by the VCC commit, with their function names.
    Returns list of dicts: {filepath, old_path, filename, before_names, after_names}

    Cached per vcc_hash (not per filename) since we want to search across all files.
    """
    if vcc_hash in _VCC_ALL_FILES_CACHE:
        return _VCC_ALL_FILES_CACHE[vcc_hash]

    results: List[Dict] = []
    try:
        for commit in _pydriller_traverse(repo_path, vcc_hash):
            for f in commit.modified_files:
                if not is_c_cpp(f.filename):
                    continue
                before_names: set = set()
                after_names: set = set()
                try:
                    methods_after, methods_before = changed_methods_both(f)
                    before_names = {m.name for m in methods_before}
                    after_names = {m.name for m in methods_after}
                except Exception:
                    pass
                results.append({
                    'filepath': f.new_path or f.old_path or f.filename,
                    'old_path': f.old_path or '',
                    'filename': f.filename,
                    'before_names': before_names,
                    'after_names': after_names,
                    'source_before': f.source_code_before or '',
                    'source_after': f.source_code or '',
                })
    except Exception as e:
        logging.debug(f"VCC all-files diff lookup failed for {vcc_hash[:8]}: {e}")

    _VCC_ALL_FILES_CACHE[vcc_hash] = results
    return results


def _find_function_in_vcc_diff_files(
    fc_fn_name: str,
    vcc_hash: str,
    repo: Repo,
    repo_path: str,
    exclude_filenames: set,
    vcc_diff_cache: Dict[Tuple[str, str], Tuple[set, set]],
) -> Tuple[Optional[FunctionRecord], Optional[str]]:
    """
    Search ALL files modified by the VCC commit for a function matching fc_fn_name.

    Strategy (in order):
      1. Exact name match in any VCC-modified file's function list
      2. Fuzzy name match (>= CROSS_FILE_FUZZY_THRESHOLD) across VCC-modified files

    Returns (FunctionRecord, vcc_change_type) or (None, None).
    Only searches files NOT in exclude_filenames (already processed).
    """
    vcc_files = _get_vcc_diff_modified_files(repo_path, vcc_hash)
    if not vcc_files:
        return None, None

    best_match = None   # (fn_dict, file_info, ratio)
    best_ratio = 0.0

    # Fix 3: Two-pass search. Pass 1: before-side functions (existing, higher priority).
    # Pass 2: after-side functions (ADD — VCC may introduce vulnerable function from scratch).
    add_candidates = []  # deferred (fn, file_info, content) for after-side

    for file_info in vcc_files:
        if file_info['filename'] in exclude_filenames:
            continue

        filepath = file_info['filepath']

        # Parse before-side functions first (higher priority)
        content_before = file_info['source_before']
        if not content_before:
            content_before = get_file_content_at_commit(repo, vcc_hash + '^', filepath)
        content_after = file_info['source_after']
        if not content_after:
            content_after = get_file_content_at_commit(repo, vcc_hash, filepath)

        # Primary: search in before-side (existing functions)
        content = content_before or content_after
        if not content:
            continue

        functions = parse_functions_from_source(filepath, content)

        # Exact match first (before-side)
        for fn in functions:
            if fn['name'] == fc_fn_name:
                return _build_cross_file_result(
                    fn, file_info, content, vcc_hash, repo_path, vcc_diff_cache
                )

        # Fuzzy match — track best across all files (before-side)
        for fn in functions:
            ratio = SequenceMatcher(None, _unqualified(fc_fn_name), _unqualified(fn['name'])).ratio()
            if ratio > best_ratio and ratio >= CROSS_FILE_FUZZY_THRESHOLD:
                best_ratio = ratio
                best_match = (fn, file_info, content)

        # Fix 3: Also parse after-side for ADD functions if different from before
        if content_after and content_after != content:
            after_functions = parse_functions_from_source(filepath, content_after)
            if after_functions:
                add_candidates.append((after_functions, file_info, content_after))

    if best_match is not None:
        fn, file_info, content = best_match
        logging.info(
            f"VCC {vcc_hash[:8]}: cross-file fuzzy match '{fc_fn_name}' -> "
            f"'{fn['name']}' in {file_info['filename']} (ratio={best_ratio:.2f})"
        )
        return _build_cross_file_result(
            fn, file_info, content, vcc_hash, repo_path, vcc_diff_cache
        )

    # Fix 3: Search ADD functions (after-side) as lower-priority fallback
    add_best_match = None
    add_best_ratio = 0.0
    for after_functions, file_info, content_after in add_candidates:
        for fn in after_functions:
            if fn['name'] == fc_fn_name:
                # Exact match in ADD pool — build result with before_change=False
                record, vcc_ct = _build_cross_file_result(
                    fn, file_info, content_after, vcc_hash, repo_path, vcc_diff_cache
                )
                record.before_change = 'False'
                logging.info(
                    f"VCC {vcc_hash[:8]}: cross-file ADD match '{fc_fn_name}' "
                    f"in {file_info['filename']} (after-side)"
                )
                return record, vcc_ct

        for fn in after_functions:
            ratio = SequenceMatcher(None, _unqualified(fc_fn_name), _unqualified(fn['name'])).ratio()
            if ratio > add_best_ratio and ratio >= CROSS_FILE_FUZZY_THRESHOLD:
                add_best_ratio = ratio
                add_best_match = (fn, file_info, content_after)

    if add_best_match is not None:
        fn, file_info, content_after = add_best_match
        logging.info(
            f"VCC {vcc_hash[:8]}: cross-file ADD fuzzy match '{fc_fn_name}' -> "
            f"'{fn['name']}' in {file_info['filename']} (ratio={add_best_ratio:.2f})"
        )
        record, vcc_ct = _build_cross_file_result(
            fn, file_info, content_after, vcc_hash, repo_path, vcc_diff_cache
        )
        record.before_change = 'False'
        return record, vcc_ct

    return None, None


def _build_cross_file_result(
    fn: Dict,
    file_info: Dict,
    content: str,
    vcc_hash: str,
    repo_path: str,
    vcc_diff_cache: Dict[Tuple[str, str], Tuple[set, set]],
) -> Tuple[FunctionRecord, str]:
    """
    Build a FunctionRecord + change_type for a cross-file match.
    Fix 2: Uses extended classifier; returns list when RENAME is split.
    """
    filepath = file_info['filepath']
    basename = file_info['filename']

    vcc_change_type, rename_info = classify_vcc_change_type_extended(
        fn_name=fn['name'],
        vcc_hash=vcc_hash,
        filename=basename,
        repo_path=repo_path,
        vcc_diff_cache=vcc_diff_cache,
    )

    # Fix 2: If RENAME with low similarity, we still return a single record here
    # because the caller in _find_function_in_vcc_diff_files returns a single record.
    # The split logic for cross-file is handled at the top-level process_vcc_commit.
    # Store rename_info as an attribute for the caller to inspect.

    record = FunctionRecord(
        hash=vcc_hash, commit_label='VCC',
        name=fn['name'], filename=basename,
        num_lines_of_code=fn['nloc'], complexity=fn['complexity'],
        token_count=fn['token_count'], parameters=str(fn['parameters']),
        signature=fn['signature'], start_line=fn['start_line'],
        end_line=fn['end_line'], length=fn['length'],
        top_nesting_level=fn['top_nesting_level'],
        code=fn['code'], before_change='True',
        function_change_type=vcc_change_type,
        extraction_method='cross_file',
    )

    return record, vcc_change_type


def classify_vcc_change_type(
    fn_name: str,
    vcc_hash: str,
    filename: str,
    repo_path: str,
    vcc_diff_cache: Dict[Tuple[str, str], Tuple[set, set]],
) -> str:
    """
    Classify the change type of a function as seen from the VCC commit's own diff.

    Decision tree (in priority order):
      1. REFACTOR : the VCC commit's diff touched more than REFACTOR_METHOD_THRESHOLD
                    distinct functions in this file (large structural change, e.g. mass
                    rename/refactor). Derived from the VCC diff, NOT from the total
                    function count in the file snapshot.
      2. MODIFY   : function name in both before_names and after_names of VCC diff
      3. ADD      : function name only in after_names of VCC diff
      4. DELETE   : function name only in before_names with no fuzzy rename match
      5. RENAME   : fuzzy match found between before/after names
      6. MODIFY   : function exists in VCC snapshot but is NOT in the VCC diff at all
                    (indirect/context case — vulnerable code existed at VCC time but
                     the VCC commit was not directly modifying this function)
    """
    before_names, after_names = _get_vcc_diff_names(
        repo_path, vcc_hash, filename, vcc_diff_cache
    )

    # REFACTOR: count distinct functions touched by VCC diff (not total in file)
    num_diff_methods = len(before_names | after_names)
    if num_diff_methods > REFACTOR_METHOD_THRESHOLD:
        return 'REFACTOR'

    # If neither before nor after has this function name, the function was not
    # part of the VCC diff at all — it's an indirect/context record (MODIFY).
    if fn_name not in before_names and fn_name not in after_names:
        return 'MODIFY'

    common = before_names & after_names
    only_before = before_names - after_names
    only_after  = after_names  - before_names
    renames = detect_renames(only_before, only_after)
    rename_targets = set(renames.values())

    if fn_name in common:
        return 'MODIFY'
    if fn_name in only_after:
        return 'ADD'
    if fn_name in renames:
        return 'RENAME'
    if fn_name in rename_targets:
        return 'RENAME'
    if fn_name in only_before:
        return 'DELETE'

    # Fallback: function exists in snapshot but not clearly categorised
    return 'MODIFY'


def classify_vcc_change_type_extended(
    fn_name: str,
    vcc_hash: str,
    filename: str,
    repo_path: str,
    vcc_diff_cache: Dict[Tuple[str, str], Tuple[set, set]],
) -> Tuple[str, Optional[Dict]]:
    """
    Fix 2: Extended VCC change type classification that also returns rename pair info.
    Returns (change_type, rename_info) where rename_info is:
      - None for non-rename types
      - {'old_name': str, 'new_name': str, 'ratio': float} for RENAME
    When ratio < RENAME_SPLIT_THRESHOLD, the caller should split into DELETE+ADD.
    """
    before_names, after_names = _get_vcc_diff_names(
        repo_path, vcc_hash, filename, vcc_diff_cache
    )

    num_diff_methods = len(before_names | after_names)
    if num_diff_methods > REFACTOR_METHOD_THRESHOLD:
        return 'REFACTOR', None

    if fn_name not in before_names and fn_name not in after_names:
        return 'MODIFY', None

    common = before_names & after_names
    only_before = before_names - after_names
    only_after  = after_names  - before_names
    renames = detect_renames(only_before, only_after)
    rename_targets = set(renames.values())

    if fn_name in common:
        return 'MODIFY', None
    if fn_name in only_after:
        return 'ADD', None

    if fn_name in renames:
        new_name = renames[fn_name]
        ratio = SequenceMatcher(None, _unqualified(fn_name), _unqualified(new_name)).ratio()
        return 'RENAME', {'old_name': fn_name, 'new_name': new_name, 'ratio': ratio}

    if fn_name in rename_targets:
        # Find the old name that maps to this target
        old_name = next((k for k, v in renames.items() if v == fn_name), None)
        if old_name:
            ratio = SequenceMatcher(None, _unqualified(old_name), _unqualified(fn_name)).ratio()
            return 'RENAME', {'old_name': old_name, 'new_name': fn_name, 'ratio': ratio}
        return 'RENAME', None

    if fn_name in only_before:
        return 'DELETE', None

    return 'MODIFY', None


# ---------------------------------------------------------------------------
# VCC processing: find FC functions/hunks in VCC commit snapshot
# ---------------------------------------------------------------------------

def process_vcc_commit(
    vcc_hash: str,
    fc_func_records: List[FunctionRecord],
    fc_hunk_records: List[HunkRecord],
    fc_file_records: List[FileRecord],
    repo: Repo,
    repo_path: str,
    vcc_diff_cache: Dict[Tuple[str, str], Tuple[set, set]],
) -> Tuple[List[FileRecord], List[FunctionRecord], List[HunkRecord], int]:
    """
    For each FC function/hunk, locate the equivalent in the VCC commit snapshot.
    Function lookup: by name (exact → fuzzy).
    Hunk lookup: by content matching in the VCC file.

    v4 change: VCC records get their own function_change_type derived from the
    VCC commit's own diff (not inherited from FC).

    Returns (vcc_file_records, vcc_func_records, vcc_hunk_records, n_missing)
    where n_missing is the count of functions for which all fallbacks failed.
    """
    vcc_file_records: List[FileRecord] = []
    vcc_func_records: List[FunctionRecord] = []
    vcc_hunk_records: List[HunkRecord] = []
    n_missing: int = 0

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
        return vcc_file_records, vcc_func_records, vcc_hunk_records, n_missing

    processed_paths: set = set()
    # Track filenames whose path could not be resolved — candidates for cross-file search
    unresolved_filenames: List[str] = []

    for filename in all_files:
        fc_fr = fc_file_by_name.get(filename)
        candidate_path = (fc_fr.old_path if fc_fr and fc_fr.old_path else filename)

        vcc_path = resolve_path_at_commit(repo, vcc_hash, candidate_path)
        if not vcc_path or vcc_path in processed_paths:
            if not vcc_path:
                logging.debug(f"VCC {vcc_hash[:8]}: cannot resolve {candidate_path}")
                unresolved_filenames.append(filename)
            continue
        processed_paths.add(vcc_path)

        content = get_file_content_at_commit(repo, vcc_hash, vcc_path)
        if not content:
            # v4: if the VCC commit itself deleted this file, try the parent commit.
            # The vulnerable code existed in the version just before the deletion.
            content = get_file_content_at_commit(repo, vcc_hash + '^', vcc_path)
            if content:
                logging.debug(
                    f"VCC {vcc_hash[:8]}: file {vcc_path} not in VCC tree, "
                    f"fell back to parent commit {vcc_hash[:8]}^"
                )
            else:
                logging.debug(f"VCC {vcc_hash[:8]}: empty content for {vcc_path} (and parent)")
                continue

        vcc_lines = content.split('\n')
        vcc_functions = parse_functions_from_source(vcc_path, content)

        # File-level metrics
        analysis = lizard.analyze_file.analyze_source_code(vcc_path, content)
        num_method_changed_vcc = len(analysis.function_list)

        # Fix 4: Populate VCC file_info with diff and line counts from pydriller.
        vcc_diff = ''
        vcc_diff_parsed = ''
        vcc_lines_added = 0
        vcc_lines_deleted = 0
        vcc_code_after = ''
        vcc_change_type_file = 'MODIFIED'
        vcc_old_path = vcc_path
        vcc_new_path = vcc_path
        vcc_mod_files = _get_vcc_diff_modified_files(repo_path, vcc_hash)
        _vcc_path_norm = vcc_path.lstrip('/')
        for vf in vcc_mod_files:
            _vf_full = vf.get('filepath', vf['filename']).lstrip('/')
            _vf_match = (
                _vf_full == _vcc_path_norm or
                os.path.basename(vf['filename']) == os.path.basename(vcc_path)
            )
            if not _vf_match:
                continue
            if _vf_full != _vcc_path_norm:
                logging.debug(
                    f"VCC {vcc_hash[:8]}: basename fallback matched "
                    f"'{vf['filename']}' to '{vcc_path}'"
                )
            # Re-traverse to get the full pydriller file object for diff info
            try:
                for _commit in _pydriller_traverse(repo_path, vcc_hash):
                    for _f in _commit.modified_files:
                        _f_full = (_f.new_path or _f.old_path or _f.filename).lstrip('/')
                        if (_f_full == _vcc_path_norm or
                                os.path.basename(_f.filename) == os.path.basename(vcc_path)):
                            vcc_diff = _f.diff or ''
                            vcc_diff_parsed = str(_f.diff_parsed) if _f.diff_parsed else ''
                            vcc_lines_added = _f.added_lines
                            vcc_lines_deleted = _f.deleted_lines
                            vcc_code_after = _f.source_code or ''
                            vcc_change_type_file = str(_f.change_type)
                            vcc_old_path = _f.old_path or vcc_path
                            vcc_new_path = _f.new_path or vcc_path
                            break
                    break
            except Exception:
                pass
            break

        vcc_file_records.append(FileRecord(
            hash=vcc_hash, commit_label='VCC',
            filename=os.path.basename(vcc_path),
            old_path=vcc_old_path, new_path=vcc_new_path,
            change_type=vcc_change_type_file, diff=vcc_diff, diff_parsed=vcc_diff_parsed,
            num_lines_added=vcc_lines_added, num_lines_deleted=vcc_lines_deleted,
            code_after=vcc_code_after, code_before=content,
            num_method_changed=num_method_changed_vcc,
            num_lines_of_code=len(vcc_lines),
            complexity=sum(f.cyclomatic_complexity for f in analysis.function_list),
            token_count=sum(f.token_count for f in analysis.function_list),
        ))

        is_header = vcc_path.lower().endswith(('.h', '.hpp', '.hxx', '.hh'))

        # --- Match functions (v4 enhanced: fuzzy_low → cross-file → hunk fallback) ---
        # v4: keyed by (filename, name) to avoid false deduplication across files
        matched_names: set = set()
        for fc_fn in funcs_by_file.get(filename, []):
            vcc_fn, strategy = find_function_by_name_v4(fc_fn.name, vcc_functions)

            if vcc_fn is not None and (vcc_path, vcc_fn['name']) not in matched_names:
                matched_names.add((vcc_path, vcc_fn['name']))

                # Fix 2 + Fix 5: use extended classifier for rename split detection
                vcc_change_type, rename_info = classify_vcc_change_type_extended(
                    fn_name=vcc_fn['name'],
                    vcc_hash=vcc_hash,
                    filename=filename,
                    repo_path=repo_path,
                    vcc_diff_cache=vcc_diff_cache,
                )

                # Fix 2: Split RENAME into DELETE+ADD when names differ significantly
                if vcc_change_type == 'RENAME' and rename_info and rename_info['ratio'] < RENAME_SPLIT_THRESHOLD:
                    old_name = rename_info['old_name']
                    new_name = rename_info['new_name']
                    logging.info(
                        f"VCC {vcc_hash[:8]}: splitting RENAME into DELETE+ADD: "
                        f"'{old_name}' -> '{new_name}' (ratio={rename_info['ratio']:.2f})"
                    )
                    # Find old function (before_change=True) — the deleted one
                    old_fn = find_function_by_name(old_name, vcc_functions)
                    # Find new function (before_change=False) — the added one
                    new_fn = find_function_by_name(new_name, vcc_functions)

                    if old_fn:
                        vcc_func_records.append(FunctionRecord(
                            hash=vcc_hash, commit_label='VCC',
                            name=old_fn['name'], filename=os.path.basename(vcc_path),
                            num_lines_of_code=old_fn['nloc'], complexity=old_fn['complexity'],
                            token_count=old_fn['token_count'], parameters=str(old_fn['parameters']),
                            signature=old_fn['signature'], start_line=old_fn['start_line'],
                            end_line=old_fn['end_line'], length=old_fn['length'],
                            top_nesting_level=old_fn['top_nesting_level'],
                            code=old_fn['code'], before_change='True',
                            function_change_type='DELETE',
                            extraction_method='fc_anchored',
                        ))
                    if new_fn:
                        vcc_func_records.append(FunctionRecord(
                            hash=vcc_hash, commit_label='VCC',
                            name=new_fn['name'], filename=os.path.basename(vcc_path),
                            num_lines_of_code=new_fn['nloc'], complexity=new_fn['complexity'],
                            token_count=new_fn['token_count'], parameters=str(new_fn['parameters']),
                            signature=new_fn['signature'], start_line=new_fn['start_line'],
                            end_line=new_fn['end_line'], length=new_fn['length'],
                            top_nesting_level=new_fn['top_nesting_level'],
                            code=new_fn['code'], before_change='False',
                            function_change_type='ADD',
                            extraction_method='fc_anchored',
                        ))
                    continue

                vcc_func_records.append(FunctionRecord(
                    hash=vcc_hash, commit_label='VCC',
                    name=vcc_fn['name'], filename=os.path.basename(vcc_path),
                    num_lines_of_code=vcc_fn['nloc'], complexity=vcc_fn['complexity'],
                    token_count=vcc_fn['token_count'], parameters=str(vcc_fn['parameters']),
                    signature=vcc_fn['signature'], start_line=vcc_fn['start_line'],
                    end_line=vcc_fn['end_line'], length=vcc_fn['length'],
                    top_nesting_level=vcc_fn['top_nesting_level'],
                    code=vcc_fn['code'], before_change='True',
                    function_change_type=vcc_change_type,
                    extraction_method='fc_anchored',
                ))
                continue

            # Cross-file search
            cross_fn, cross_path = cross_file_search(fc_fn.name, repo, vcc_hash, vcc_path)
            if cross_fn is not None and cross_path is not None:
                # v4: classify using cross-file's filename
                vcc_change_type = classify_vcc_change_type(
                    fn_name=cross_fn['name'],
                    vcc_hash=vcc_hash,
                    filename=os.path.basename(cross_path),
                    repo_path=repo_path,
                    vcc_diff_cache=vcc_diff_cache,
                )
                vcc_func_records.append(FunctionRecord(
                    hash=vcc_hash, commit_label='VCC',
                    name=cross_fn['name'], filename=os.path.basename(cross_path),
                    num_lines_of_code=cross_fn['nloc'], complexity=cross_fn['complexity'],
                    token_count=cross_fn['token_count'], parameters=str(cross_fn['parameters']),
                    signature=cross_fn['signature'], start_line=cross_fn['start_line'],
                    end_line=cross_fn['end_line'], length=cross_fn['length'],
                    top_nesting_level=cross_fn['top_nesting_level'],
                    code=cross_fn['code'], before_change='True',
                    function_change_type=vcc_change_type,
                    extraction_method='cross_file',
                ))
                continue

            # Header whole-file hunk
            if is_header and not vcc_functions:
                hunk = extract_header_hunk(repo, vcc_hash, vcc_path,
                                           fc_fn.function_change_type)
                if hunk:
                    vcc_hunk_records.append(hunk)
                    continue

            # VCC hunk fallback using FC function as location reference
            hunk = extract_vcc_hunk_from_fc_reference(
                repo, vcc_hash, vcc_path,
                fc_fn.code, fc_fn.start_line, fc_fn.end_line,
                fc_fn.function_change_type,
            )
            if hunk:
                vcc_hunk_records.append(hunk)
            else:
                # v4: elevated from DEBUG to WARNING; tracked in stats
                n_missing += 1
                logging.warning(
                    f"VCC {vcc_hash[:8]}: function '{fc_fn.name}' not found in {vcc_path} "
                    f"(all fallbacks exhausted)"
                )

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
                code=snippet, before_change='True',
                function_change_type='MODIFY',
                node_type='hunk',
            ))

    # ---- CROSS-FILE FALLBACK for unresolved filenames ----
    # When resolve_path_at_commit failed (file renamed/moved between VCC and FC),
    # search ALL files the VCC commit modified for matching function names.
    # This catches cases like:
    #   FC modifies ConvBackpropComputeDimensionsV2 in conv_grad_shape_utils.cc
    #   VCC modifies ConvBackpropComputeDimensions  in conv_grad_ops.cc
    # where the file was renamed between VCC and FC time.
    if unresolved_filenames:
        # Basenames of files already successfully processed — skip these in cross-file search
        resolved_basenames = {os.path.basename(p) for p in processed_paths}

        for filename in unresolved_filenames:
            fc_fns = funcs_by_file.get(filename, [])
            if not fc_fns:
                continue

            for fc_fn in fc_fns:
                record, vcc_change_type = _find_function_in_vcc_diff_files(
                    fc_fn_name=fc_fn.name,
                    vcc_hash=vcc_hash,
                    repo=repo,
                    repo_path=repo_path,
                    exclude_filenames=resolved_basenames,
                    vcc_diff_cache=vcc_diff_cache,
                )
                if record is not None:
                    logging.info(
                        f"VCC {vcc_hash[:8]}: cross-file rename recovery: "
                        f"FC '{fc_fn.name}' in {filename} -> "
                        f"VCC '{record.name}' in {record.filename}"
                    )
                    vcc_func_records.append(record)

                    # Also emit a file record for the cross-file match if not already present
                    cross_basename = record.filename
                    if cross_basename not in {r.filename for r in vcc_file_records}:
                        # Find the full path from VCC diff metadata
                        vcc_diff_files = _get_vcc_diff_modified_files(repo_path, vcc_hash)
                        for fi in vcc_diff_files:
                            if fi['filename'] == cross_basename:
                                cross_content = fi['source_before'] or fi['source_after']
                                if not cross_content:
                                    cross_content = get_file_content_at_commit(
                                        repo, vcc_hash, fi['filepath']
                                    )
                                if cross_content:
                                    cross_lines = cross_content.split('\n')
                                    cross_analysis = lizard.analyze_file.analyze_source_code(
                                        fi['filepath'], cross_content
                                    )
                                    # Fix 4: populate diff/line counts for cross-file VCC records
                                    xf_diff = ''
                                    xf_diff_parsed = ''
                                    xf_lines_added = 0
                                    xf_lines_deleted = 0
                                    xf_code_after = ''
                                    xf_change_type = 'MODIFIED'
                                    xf_old_path = fi.get('old_path', fi['filepath'])
                                    xf_new_path = fi['filepath']
                                    try:
                                        for _commit in _pydriller_traverse(repo_path, vcc_hash):
                                            for _f in _commit.modified_files:
                                                if os.path.basename(_f.filename) == cross_basename:
                                                    xf_diff = _f.diff or ''
                                                    xf_diff_parsed = str(_f.diff_parsed) if _f.diff_parsed else ''
                                                    xf_lines_added = _f.added_lines
                                                    xf_lines_deleted = _f.deleted_lines
                                                    xf_code_after = _f.source_code or ''
                                                    xf_change_type = str(_f.change_type)
                                                    xf_old_path = _f.old_path or fi['filepath']
                                                    xf_new_path = _f.new_path or fi['filepath']
                                                    break
                                            break
                                    except Exception:
                                        pass
                                    vcc_file_records.append(FileRecord(
                                        hash=vcc_hash, commit_label='VCC',
                                        filename=cross_basename,
                                        old_path=xf_old_path,
                                        new_path=xf_new_path,
                                        change_type=xf_change_type,
                                        diff=xf_diff,
                                        diff_parsed=xf_diff_parsed,
                                        num_lines_added=xf_lines_added,
                                        num_lines_deleted=xf_lines_deleted,
                                        code_after=xf_code_after,
                                        code_before=cross_content,
                                        num_method_changed=len(cross_analysis.function_list),
                                        num_lines_of_code=len(cross_lines),
                                        complexity=sum(
                                            f.cyclomatic_complexity
                                            for f in cross_analysis.function_list
                                        ),
                                        token_count=sum(
                                            f.token_count
                                            for f in cross_analysis.function_list
                                        ),
                                    ))
                                break
                else:
                    n_missing += 1
                    logging.warning(
                        f"VCC {vcc_hash[:8]}: function '{fc_fn.name}' (from {filename}) "
                        f"not found in any VCC-modified file (cross-file search exhausted)"
                    )

    # Fix 5 fallback: if ZERO function records were produced for this VCC hash after
    # FC-anchored + cross-file search, extract ALL functions modified in the VCC diff
    # (v2-style) and tag them extraction_method='fallback'. Safety net only.
    if not vcc_func_records:
        vcc_diff_files = _get_vcc_diff_modified_files(repo_path, vcc_hash)
        fallback_count = 0
        for file_info in vcc_diff_files:
            filepath = file_info['filepath']
            basename = file_info['filename']
            b_names = file_info.get('before_names', set())
            a_names = file_info.get('after_names', set())
            all_changed = b_names | a_names
            if not all_changed:
                continue

            # Get content to parse full function bodies
            content = file_info.get('source_before') or file_info.get('source_after')
            if not content:
                content = get_file_content_at_commit(repo, vcc_hash, filepath)
            if not content:
                content = get_file_content_at_commit(repo, vcc_hash + '^', filepath)
            if not content:
                continue

            functions = parse_functions_from_source(filepath, content)
            for fn in functions:
                if fn['name'] in all_changed:
                    # Determine change type
                    if fn['name'] in b_names and fn['name'] in a_names:
                        fct = 'MODIFY'
                        bc = 'True'
                    elif fn['name'] in a_names:
                        fct = 'ADD'
                        bc = 'False'
                    else:
                        fct = 'DELETE'
                        bc = 'True'

                    vcc_func_records.append(FunctionRecord(
                        hash=vcc_hash, commit_label='VCC',
                        name=fn['name'], filename=basename,
                        num_lines_of_code=fn['nloc'], complexity=fn['complexity'],
                        token_count=fn['token_count'], parameters=str(fn['parameters']),
                        signature=fn['signature'], start_line=fn['start_line'],
                        end_line=fn['end_line'], length=fn['length'],
                        top_nesting_level=fn['top_nesting_level'],
                        code=fn['code'], before_change=bc,
                        function_change_type=fct,
                        extraction_method='fallback',
                    ))
                    fallback_count += 1

        if fallback_count > 0:
            logging.info(
                f"VCC {vcc_hash[:8]}: fallback extracted {fallback_count} functions "
                f"from VCC diff (v2-style)"
            )

    return vcc_file_records, vcc_func_records, vcc_hunk_records, n_missing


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

    v4: passes repo_path through to process_vcc_commit for VCC diff classification.
        Tracks vcc_functions_missing counter and reports in stats.
    """
    fc_hash = task['fc_hash']
    vcc_hashes = task['vcc_hashes']
    repo_path = task['repo_path']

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
            'vcc_functions_missing': 0,  # v4: count of functions where all fallbacks failed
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

    # v4: shared VCC diff cache for this worker (one FC + all its VCCs)
    # Keyed by (vcc_hash, filename); populated lazily in classify_vcc_change_type
    vcc_diff_cache: Dict[Tuple[str, str], Tuple[set, set]] = {}

    # --- Process each VCC ---
    for vcc_hash in vcc_hashes:
        try:
            vcc_files, vcc_funcs, vcc_hunks, n_missing = process_vcc_commit(
                vcc_hash, fc_funcs, fc_hunks, fc_files, repo, repo_path, vcc_diff_cache
            )
            result['files'].extend([asdict(r) for r in vcc_files])
            result['functions'].extend([asdict(r) for r in vcc_funcs])
            result['hunks'].extend([asdict(r) for r in vcc_hunks])

            result['stats']['vcc_functions_missing'] += n_missing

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

    if result['stats']['vcc_functions_missing'] > 0:
        logging.info(
            f"FC {fc_hash[:8]}: {result['stats']['vcc_functions_missing']} "
            f"VCC function(s) exhausted all fallbacks"
        )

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
    Write file_info_v4.csv, function_info_v4.csv, hunk_info_v4.csv.
    Returns (n_files, n_funcs, n_hunks) after dedup.
    """
    os.makedirs(output_dir, exist_ok=True)
    func_columns_ext = function_columns + FUNC_EXTRA_COLS
    hunk_columns = function_columns + HUNK_EXTRA_COLS

    def _df(records: List[Dict], cols: List[str], dedup_keys: List[str]) -> pd.DataFrame:
        if not records:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame(records).reindex(columns=cols, fill_value='')
        return df.drop_duplicates(subset=dedup_keys)

    file_df = _df(all_files, file_columns, ['hash', 'filename', 'commit_label'])
    func_df = _df(all_funcs, func_columns_ext, ['hash', 'filename', 'name', 'before_change'])
    hunk_df = _df(all_hunks, hunk_columns, ['hash', 'filename', 'name', 'before_change'])

    file_df.to_csv(os.path.join(output_dir, f'file_info_v4_chunk{chunk_id}.csv'), index=False)
    func_df.to_csv(os.path.join(output_dir, f'function_info_v4_chunk{chunk_id}.csv'), index=False)
    hunk_df.to_csv(os.path.join(output_dir, f'hunk_info_v4_chunk{chunk_id}.csv'), index=False)

    return len(file_df), len(func_df), len(hunk_df)


def append_repo_outputs(
    r_files: List[Dict],
    r_funcs: List[Dict],
    r_hunks: List[Dict],
    output_dir: str,
    chunk_id: int,
) -> None:
    """
    Append one repo's records to the per-chunk partial CSVs immediately after
    the repo finishes.  On first call (no file yet) writes header; subsequent
    calls append without header.  Enables resume after kill.
    """
    os.makedirs(output_dir, exist_ok=True)
    func_columns_ext = function_columns + FUNC_EXTRA_COLS
    hunk_columns = function_columns + HUNK_EXTRA_COLS

    def _write(records, cols, path):
        if not records:
            return
        df = pd.DataFrame(records).reindex(columns=cols, fill_value='')
        write_header = not os.path.exists(path)
        df.to_csv(path, mode='a', index=False, header=write_header)

    _write(r_files, file_columns,
           os.path.join(output_dir, f'file_info_v4_chunk{chunk_id}.csv'))
    _write(r_funcs, func_columns_ext,
           os.path.join(output_dir, f'function_info_v4_chunk{chunk_id}.csv'))
    _write(r_hunks, hunk_columns,
           os.path.join(output_dir, f'hunk_info_v4_chunk{chunk_id}.csv'))


def load_done_repos(output_dir: str, chunk_id: int) -> set:
    """Return set of repo_urls already fully written to the partial CSVs."""
    import json as _json
    path = os.path.join(output_dir, f'done_repos_chunk{chunk_id}.json')
    if os.path.exists(path):
        with open(path) as f:
            return set(_json.load(f))
    return set()


def mark_repo_done(output_dir: str, chunk_id: int, repo_url: str) -> None:
    """Append repo_url to the done-repos list for this chunk."""
    import json as _json
    done = load_done_repos(output_dir, chunk_id)
    done.add(repo_url)
    path = os.path.join(output_dir, f'done_repos_chunk{chunk_id}.json')
    with open(path, 'w') as f:
        _json.dump(sorted(done), f, indent=2)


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
            return int(fc_hash, 16) % num_chunks
        else:
            return int(hashlib.md5(repo_url.encode()).hexdigest(), 16) % num_chunks

    df = df.copy()
    if df.empty:
        df['chunk_id'] = pd.Series(dtype=int)
        return df
    df['chunk_id'] = df.apply(_chunk, axis=1)
    return df


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_level: str, log_dir: str, chunk_id: int, job_id: str = ''):
    """
    Configure logging to both console and a per-chunk log file.
    File: logs/extraction_v4_{job_id}_{chunk_id}.log
    """
    os.makedirs(log_dir, exist_ok=True)
    suffix = f"{job_id}_{chunk_id}" if job_id else str(chunk_id)
    log_file = os.path.join(log_dir, f"extraction_v4_{suffix}.log")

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
# Progress checkpoint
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
            'vcc_functions_missing': stats.get('vcc_functions_missing', 0),
        },
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
    }
    path = os.path.join(output_dir, f'checkpoint_chunk{chunk_id}.json')
    with open(path, 'w') as f:
        import json
        json.dump(checkpoint, f, indent=2)


# ---------------------------------------------------------------------------
# run_repo — with checkpointing and richer logging
# ---------------------------------------------------------------------------

def run_repo(
    pairs_df: pd.DataFrame,
    repo_url: str,
    repo_path: str,
    output_dir: str,
    workers: int,
    chunk_id: int = 0,
    cumulative_stats: Optional[Dict] = None,
) -> Tuple[Dict, List[Dict], List[Dict], List[Dict]]:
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
        'vcc_with_hunks': 0, 'vcc_nothing': 0,
        'vcc_functions_missing': 0,
        'errors': 0,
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
                repo_stats['fc_ok']                 += int(s['fc_ok'])
                repo_stats['fc_has_functions']      += int(s['fc_has_functions'])
                repo_stats['fc_has_hunks']          += int(s['fc_has_hunks'])
                repo_stats['vcc_total']             += s['vcc_total']
                repo_stats['vcc_with_functions']    += s['vcc_with_functions']
                repo_stats['vcc_with_hunks']        += s['vcc_with_hunks']
                repo_stats['vcc_nothing']           += s['vcc_nothing']
                repo_stats['vcc_functions_missing'] += s.get('vcc_functions_missing', 0)
                repo_stats['errors']                += s['errors']
            except Exception as e:
                logging.error(f"FC {fc_hash[:8]} future raised: {e}")
                repo_stats['errors'] += 1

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
        for k in ('vcc_total', 'vcc_with_functions', 'vcc_with_hunks',
                  'vcc_nothing', 'vcc_functions_missing', 'errors'):
            merged_stats[k] = merged_stats.get(k, 0) + cumulative_stats.get(k, 0)

    write_checkpoint(output_dir, chunk_id, done, len(tasks),
                     len(all_files), len(all_funcs), len(all_hunks), merged_stats)

    return repo_stats, all_files, all_funcs, all_hunks


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="FC-anchored function/file/hunk extraction v4 (VCC own change type)"
    )
    _ROOT = Path(__file__).resolve().parents[1]
    _DATA = _ROOT / 'DATA_FINAL'
    p.add_argument('--data-file', default=str(_DATA / 'processed' / 'cve_fc_vcc_mapping.csv'))
    p.add_argument('--output-dir', default=str(_DATA / 'v4'))
    p.add_argument('--log-dir',    default=str(_DATA / 'logs'))
    p.add_argument('--repo-cache', default=str(_DATA / 'repo_cache'))
    p.add_argument('--repo-url', help='Filter to a single repo URL (smoke test / debug)')
    p.add_argument('--limit-pairs', type=int, default=0,
                   help='Limit (fc,vcc) pairs processed (0=all)')
    p.add_argument('--workers', type=int, default=4,
                   help='Parallel worker processes per job (VSC: 8)')
    p.add_argument('--chunk-id', type=int, default=0,
                   help='This job\'s chunk index (SLURM_ARRAY_TASK_ID)')
    p.add_argument('--num-chunks', type=int, default=1,
                   help='Total number of chunks (SLURM array size)')
    p.add_argument('--job-id', default='',
                   help='SLURM job ID for log file naming (SLURM_ARRAY_JOB_ID)')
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
    logging.info("Function/File/Hunk Extraction v4  (VCC own function_change_type)")
    logging.info(f"  chunk_id   : {args.chunk_id} / {args.num_chunks - 1}")
    logging.info(f"  workers    : {args.workers}")
    logging.info(f"  data_file  : {args.data_file}")
    logging.info(f"  output_dir : {args.output_dir}")
    logging.info(f"  repo_cache : {args.repo_cache}")
    logging.info("=" * 60)

    # v4 optimization: only load the 3 columns needed; avoids loading large
    # string columns (diff text, code, etc.) that may be present in some data files.
    needed_cols = ['repo_url', 'fc_hash', 'vcc_hash']
    try:
        df = pd.read_csv(args.data_file, usecols=needed_cols)
    except ValueError:
        # If the file doesn't have all 3 columns, fall back to full load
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

    before_skip = len(df)
    df = df[~df['repo_url'].isin(SKIP_REPOS)]
    skipped = before_skip - len(df)
    if skipped:
        logging.info(f"Skipped {skipped} pairs from linux kernel repos")

    if args.repo_url:
        slug = args.repo_url.rstrip('/').replace('https://github.com/', '').replace('.git', '')
        df = df[df['repo_url'].str.contains(slug, case=False, na=False)]
        logging.info(f"Filtered to '{slug}': {len(df)} pairs")

    if args.limit_pairs > 0:
        df = df.head(args.limit_pairs)
        logging.info(f"Limited to {args.limit_pairs} pairs")

    repo_chunk_manifest: dict = {}
    if args.num_chunks > 1 and not args.repo_url:
        repo_chunk_manifest = build_repo_chunk_manifest(df, args.num_chunks)

    if args.num_chunks > 1:
        df = assign_chunks(df, args.num_chunks)
        before = len(df)
        df = df[df['chunk_id'] == args.chunk_id]
        pct = (len(df) / before * 100) if before > 0 else 0.0
        logging.info(
            f"Chunk {args.chunk_id}/{args.num_chunks}: "
            f"{len(df)} pairs ({pct:.1f}% of total) "
            f"across {df['repo_url'].nunique()} repos"
        )

    if df.empty:
        logging.warning("No pairs assigned to this chunk — exiting cleanly.")
        sys.exit(0)

    os.makedirs(args.output_dir, exist_ok=True)

    # Resume support: skip repos already written in a previous (interrupted) run
    done_repos = load_done_repos(args.output_dir, args.chunk_id)
    if done_repos:
        logging.info(f"Resuming: {len(done_repos)} repos already done, skipping them")

    chunk_files, chunk_funcs, chunk_hunks = [], [], []
    cumulative = {}
    job_t0 = time.time()

    repos = df['repo_url'].unique()
    for i, repo_url in enumerate(repos, 1):
        if repo_url in done_repos:
            logging.info(f"[{i}/{len(repos)}] SKIP (already done): {repo_url}")
            continue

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

        for k in ('vcc_total', 'vcc_with_functions', 'vcc_with_hunks',
                  'vcc_nothing', 'vcc_functions_missing', 'errors'):
            cumulative[k] = cumulative.get(k, 0) + repo_stats.get(k, 0)

        vt = repo_stats['vcc_total']
        fn_cov = repo_stats['vcc_with_functions'] / vt * 100 if vt else 0
        ok_cov = (vt - repo_stats['vcc_nothing']) / vt * 100 if vt else 0
        logging.info(
            f"  Done in {elapsed:.1f}s | "
            f"fn_cov={fn_cov:.1f}% total_cov={ok_cov:.1f}% | "
            f"errors={repo_stats['errors']} | "
            f"vcc_fn_missing={repo_stats.get('vcc_functions_missing', 0)}"
        )

        # Persist this repo's records immediately so progress survives a kill
        append_repo_outputs(r_files, r_funcs, r_hunks, args.output_dir, args.chunk_id)
        mark_repo_done(args.output_dir, args.chunk_id, repo_url)

        if repo_chunk_manifest and repo_path:
            expected = repo_chunk_manifest.get(repo_url, [args.chunk_id])
            mark_done_and_maybe_delete(repo_url, args.repo_cache, args.chunk_id, expected)

    if args.repo_url and args.repo_url.strip():
        # Single-repo mode (run_v4_jobs.sh calls once per repo with --repo-url).
        # append_repo_outputs() already persisted each repo's records
        # incrementally — calling save_outputs() here would OVERWRITE the
        # chunk CSV with only this one repo's data, destroying all previously
        # appended repos.  Skip it; just count what we accumulated in memory.
        # NOTE: empty-string --repo-url also falls through to batch mode below,
        # but since all repos will be in done_repos it processes 0 repos and
        # save_outputs() would write empty DataFrames — so we treat blank as
        # single-repo mode too (no-op save).
        n_files = len(chunk_files)
        n_funcs = len(chunk_funcs)
        n_hunks = len(chunk_hunks)
    else:
        # Batch mode (all repos in one invocation): safe to do a full dedup-write.
        n_files, n_funcs, n_hunks = save_outputs(
            chunk_files, chunk_funcs, chunk_hunks, args.output_dir, args.chunk_id
        )

    job_elapsed = time.time() - job_t0
    vt = cumulative.get('vcc_total', 0)
    logging.info("\n" + "=" * 60)
    logging.info("CHUNK COMPLETE")
    logging.info(f"  Total elapsed        : {job_elapsed:.1f}s")
    logging.info(f"  Saved file records   : {n_files}")
    logging.info(f"  Saved func records   : {n_funcs}")
    logging.info(f"  Saved hunk records   : {n_hunks}")
    if vt:
        logging.info(f"  VCC fn coverage      : {cumulative['vcc_with_functions']/vt*100:.1f}%")
        logging.info(f"  VCC total coverage   : {(vt-cumulative['vcc_nothing'])/vt*100:.1f}%")
        logging.info(f"  VCC nothing          : {cumulative['vcc_nothing']} / {vt}")
        logging.info(f"  VCC fn missing       : {cumulative.get('vcc_functions_missing', 0)}")
    logging.info(f"  Errors               : {cumulative.get('errors', 0)}")
    logging.info("=" * 60)


if __name__ == '__main__':
    main()
