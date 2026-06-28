#!/usr/bin/env python3
"""
Ownership Window Extraction Script

Extracts file ownership information for vulnerability analysis.
For each vulnerable file, calculates who owned how much of the code
in different time windows before the vulnerability was introduced (VCC date).

SEMANTIC DEFINITIONS:
=====================
- ownership_ratio: git blame ownership AT the anchor commit (VCC/FC date)
  → "Who wrote the code that exists at this point?"
  
- window metrics (edits, lines_added, lines_deleted): activity BEFORE anchor
  → "Who was actively modifying this file leading up to vulnerability?"

- window_start: anchor_date - window_days
- window_end: anchor_date (VCC or FC commit date)

PRIVACY:
========
Developer identities are hashed: dev_id = sha256(salt + normalized_email)
This enables:
  - Privacy-preserving analysis
  - Consistent IDs across datasets
  - Future merging with GitHub user IDs via identity resolution

Output: ownership_window.csv with columns:
- file_id: Unique identifier (hash_filename)
- commit_hash: The anchor commit (VCC or FC)
- file_path: Path to file at anchor
- window_days: Window size (30, 90, 180)
- window_start: Start of activity window (ISO date)
- window_end: Anchor commit date (ISO date)
- dev_id: Hashed developer identifier
- ownership_ratio: Fraction of lines owned at anchor (blame-based, 0-1)
- lines_owned: Lines owned by developer at anchor
- edits_in_window: Commits by developer in window (pre-anchor)
- lines_added_in_window: Lines added by developer in window
- lines_deleted_in_window: Lines deleted by developer in window
- total_lines: Total lines in file at anchor

Author: ICVul++ Project
Date: 2026-01-09
"""

import os
import sys
import json
import logging
import argparse
import tempfile
import shutil
import hashlib
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass
from collections import defaultdict
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import pandas as pd
import numpy as np
from git import Repo
from git.exc import GitCommandError, InvalidGitRepositoryError


# =============================================================================
# CONFIGURATION
# =============================================================================

WINDOW_DAYS = [30, 90, 180]  # Days before VCC to analyze

# Salt for hashing developer emails (change for your deployment)
DEV_ID_SALT = "ICVul++_2026_ownership"

# Default: don't hash emails (for research use)
DEFAULT_HASH_EMAILS = False

# Parallelization settings
DEFAULT_WORKERS = min(8, mp.cpu_count())  # Workers per node


@dataclass
class FileToProcess:
    """Information about a file to process."""
    commit_hash: str  # VCC or FC hash (anchor commit)
    file_path: str    # Path as recorded in file_info.csv
    repo_url: str
    commit_date: datetime
    cve_id: Optional[str] = None
    commit_label: Optional[str] = None  # 'VCC' or 'FC' (from new schema)


# =============================================================================
# DEVELOPER ID HASHING
# =============================================================================

def normalize_email(email: str) -> str:
    """
    Normalize email for consistent hashing.
    
    - Lowercase
    - Strip whitespace
    - Remove common suffixes (e.g., .users.noreply.github.com)
    """
    if not email:
        return ""
    
    email = email.lower().strip()
    
    # Handle GitHub noreply emails: extract username
    # e.g., "123456+username@users.noreply.github.com" -> "username@github"
    noreply_match = re.match(r'(\d+\+)?([^@]+)@users\.noreply\.github\.com', email)
    if noreply_match:
        username = noreply_match.group(2)
        return f"{username}@github.noreply"
    
    return email


def hash_dev_id(email: str, salt: str = DEV_ID_SALT) -> str:
    """
    Create privacy-preserving developer ID from email.
    
    Args:
        email: Developer's email address
        salt: Salt for hashing
    
    Returns:
        Hex string of first 16 chars of SHA256 hash
    """
    normalized = normalize_email(email)
    if not normalized:
        return "unknown"
    
    hash_input = f"{salt}:{normalized}".encode('utf-8')
    full_hash = hashlib.sha256(hash_input).hexdigest()
    
    # Return first 16 chars for readability while maintaining uniqueness
    return full_hash[:16]


# =============================================================================
# LOGGING
# =============================================================================

def setup_logging(log_dir: str, log_level: str = "INFO") -> logging.Logger:
    """Configure logging to both file and console."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"ownership_extraction_{timestamp}.log")
    
    log_format = "%(asctime)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"
    
    logger = logging.getLogger("ownership_extraction")
    logger.setLevel(getattr(logging, log_level.upper()))
    logger.handlers = []
    
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(log_format, date_format))
    logger.addHandler(file_handler)
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(logging.Formatter(log_format, date_format))
    logger.addHandler(console_handler)
    
    logger.info(f"Logging initialized. Log file: {log_file}")
    return logger


# =============================================================================
# PATH RESOLUTION
# =============================================================================

def resolve_path_at_commit(
    repo_path: str,
    commit_hash: str,
    candidate_paths: List[str],
    logger: logging.Logger,
    follow_renames: bool = True
) -> Optional[str]:
    """
    Resolve file path at a specific commit, handling renames.
    
    Files may be renamed between FC and VCC. This function:
    1. Tries each candidate path directly
    2. Optionally follows rename history to find the path at commit
    
    Args:
        repo_path: Path to git repository
        commit_hash: Target commit hash
        candidate_paths: List of possible file paths (e.g., [new_path, old_path, filename])
        logger: Logger instance
        follow_renames: Whether to use git log --follow for rename detection
    
    Returns:
        Resolved path at commit, or None if not found
    """
    # Try candidate paths directly first
    for path in candidate_paths:
        if not path or pd.isna(path):
            continue
        
        # Check if file exists at commit
        cmd = ['git', 'cat-file', '-e', f'{commit_hash}:{path}']
        result = subprocess.run(
            cmd,
            cwd=repo_path,
            capture_output=True,
            timeout=30
        )
        
        if result.returncode == 0:
            logger.debug(f"Found file at direct path: {path}")
            return path
    
    # If direct paths fail and rename following is enabled
    if follow_renames:
        for path in candidate_paths:
            if not path or pd.isna(path):
                continue
            
            try:
                # Use git log --follow to find path at commit
                cmd = [
                    'git', 'log',
                    '--follow',
                    '--diff-filter=R',  # Only renames
                    '--format=%H',
                    '-1',  # Just check if there's history
                    commit_hash,
                    '--',
                    path
                ]
                
                result = subprocess.run(
                    cmd,
                    cwd=repo_path,
                    capture_output=True,
                    text=True,
                    timeout=60
                )
                
                if result.returncode == 0 and result.stdout.strip():
                    # File has rename history, try to get old name
                    cmd = [
                        'git', 'log',
                        '--follow',
                        '--name-status',
                        '--format=',
                        '-1',
                        commit_hash,
                        '--',
                        path
                    ]
                    
                    result = subprocess.run(
                        cmd,
                        cwd=repo_path,
                        capture_output=True,
                        text=True,
                        timeout=60
                    )
                    
                    # Parse rename output: R100\told_name\tnew_name
                    for line in result.stdout.strip().split('\n'):
                        if line.startswith('R'):
                            parts = line.split('\t')
                            if len(parts) >= 2:
                                old_path = parts[1]
                                # Verify old path exists at commit
                                verify_cmd = ['git', 'cat-file', '-e', f'{commit_hash}:{old_path}']
                                if subprocess.run(verify_cmd, cwd=repo_path, capture_output=True).returncode == 0:
                                    logger.debug(f"Resolved rename: {path} -> {old_path}")
                                    return old_path
            
            except subprocess.TimeoutExpired:
                logger.debug(f"Timeout following renames for {path}")
            except Exception as e:
                logger.debug(f"Error following renames for {path}: {e}")
    
    logger.debug(f"Could not resolve any path at {commit_hash[:8]}")
    return None


# =============================================================================
# GIT OPERATIONS
# =============================================================================

def clone_repo(repo_url: str, target_dir: str, logger: logging.Logger) -> Optional[str]:
    """
    Clone a repository to target directory.
    
    Returns:
        Path to cloned repo, or None if failed
    """
    try:
        logger.info(f"Cloning {repo_url} to {target_dir}")
        
        # Ensure URL ends with .git
        if not repo_url.endswith('.git'):
            repo_url = repo_url + '.git'
        
        # Use subprocess for more control
        cmd = [
            'git', 'clone',
            '--bare',  # Bare clone is faster, no working tree needed
            repo_url,
            target_dir
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600  # 10 minute timeout for large repos
        )
        
        if result.returncode != 0:
            logger.error(f"Clone failed: {result.stderr}")
            return None
        
        logger.info(f"Successfully cloned {repo_url}")
        return target_dir
    
    except subprocess.TimeoutExpired:
        logger.error(f"Clone timed out for {repo_url}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error cloning {repo_url}: {e}")
        return None


def verify_commit_exists(repo_path: str, commit_hash: str) -> bool:
    """Check if a commit exists in the repository."""
    try:
        cmd = ['git', 'cat-file', '-t', commit_hash]
        result = subprocess.run(
            cmd,
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=10
        )
        return result.returncode == 0 and 'commit' in result.stdout
    except:
        return False


def run_git_blame(
    repo_path: str,
    commit_hash: str,
    file_path: str,
    logger: logging.Logger
) -> Optional[Dict[str, int]]:
    """
    Run git blame on a file at a specific commit.
    
    This captures OWNERSHIP AT ANCHOR - who wrote the lines that exist
    at this specific point in history.
    
    Returns:
        Dict mapping developer email to line count, or None if failed
    """
    try:
        cmd = [
            'git', 'blame',
            '--line-porcelain',
            commit_hash,
            '--',
            file_path
        ]
        
        result = subprocess.run(
            cmd,
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=120  # 2 minute timeout per file
        )
        
        if result.returncode != 0:
            logger.debug(f"git blame failed for {file_path}: {result.stderr}")
            return None
        
        # Parse blame output
        ownership = defaultdict(int)
        current_author = None
        
        for line in result.stdout.split('\n'):
            if line.startswith('author-mail '):
                # Extract email from <email@example.com>
                email = line[12:].strip().strip('<>')
                current_author = email
            elif line.startswith('\t') and current_author:
                # This is a code line
                ownership[current_author] += 1
        
        return dict(ownership)
    
    except subprocess.TimeoutExpired:
        logger.warning(f"git blame timed out for {file_path}")
        return None
    except Exception as e:
        logger.error(f"Error running git blame on {file_path}: {e}")
        return None


def get_activity_in_window(
    repo_path: str,
    file_path: str,
    end_date: datetime,
    window_days: int,
    logger: logging.Logger
) -> Dict[str, Dict[str, int]]:
    """
    Get developer activity for a file in a time window BEFORE the anchor.
    
    This captures PRE-ANCHOR ACTIVITY - modifications leading up to
    the vulnerability introduction.
    
    Returns:
        Dict mapping developer email to:
        {
            'commits': int,  # Number of commits
            'lines_added': int,
            'lines_deleted': int
        }
    """
    try:
        start_date = end_date - timedelta(days=window_days)
        
        # Format dates for git log
        since = start_date.strftime('%Y-%m-%d')
        until = end_date.strftime('%Y-%m-%d')
        
        # Use --numstat to get lines added/deleted per commit
        cmd = [
            'git', 'log',
            f'--since={since}',
            f'--until={until}',
            '--numstat',
            '--format=COMMIT_BY:%ae',  # Custom marker for parsing
            '--',
            file_path
        ]
        
        result = subprocess.run(
            cmd,
            cwd=repo_path,
            capture_output=True,
            text=True,
            timeout=60
        )
        
        if result.returncode != 0:
            return {}
        
        # Parse output
        activity = defaultdict(lambda: {'commits': 0, 'lines_added': 0, 'lines_deleted': 0})
        current_author = None
        
        for line in result.stdout.strip().split('\n'):
            if line.startswith('COMMIT_BY:'):
                current_author = line[10:]
                if current_author:
                    activity[current_author]['commits'] += 1
            elif current_author and line and not line.startswith('COMMIT_BY:'):
                # Parse numstat line: added\tdeleted\tfilename
                parts = line.split('\t')
                if len(parts) >= 2:
                    try:
                        # Handle binary files (shown as '-')
                        added = int(parts[0]) if parts[0] != '-' else 0
                        deleted = int(parts[1]) if parts[1] != '-' else 0
                        activity[current_author]['lines_added'] += added
                        activity[current_author]['lines_deleted'] += deleted
                    except ValueError:
                        pass
        
        return {k: dict(v) for k, v in activity.items()}
    
    except Exception as e:
        logger.debug(f"Error getting activity for {file_path}: {e}")
        return {}


# =============================================================================
# OWNERSHIP EXTRACTION
# =============================================================================

def _process_single_file_worker(args: Tuple) -> Tuple[List[Dict], Optional[str]]:
    """
    Worker function for parallel file processing.
    
    This is a top-level function (not a method) so it can be pickled
    for multiprocessing.
    
    Returns:
        Tuple of (records, error_message) - error_message is None if successful
    """
    (repo_path, commit_hash, candidate_paths, commit_date_iso, 
     window_days_list, hash_emails, commit_label) = args
    
    # Reconstruct datetime from ISO string (can't pickle datetime with tz)
    commit_date = None
    if commit_date_iso:
        try:
            commit_date = datetime.fromisoformat(commit_date_iso)
        except:
            pass
    
    # Create a null logger for workers (avoid logging conflicts)
    class NullLogger:
        def debug(self, *args, **kwargs): pass
        def info(self, *args, **kwargs): pass
        def warning(self, *args, **kwargs): pass
        def error(self, *args, **kwargs): pass
    
    logger = NullLogger()
    
    try:
        # First verify commit exists
        if not verify_commit_exists(repo_path, commit_hash):
            return ([], f"COMMIT_NOT_FOUND: {commit_hash[:12]}")
        
        records = extract_ownership_for_file(
            repo_path=repo_path,
            commit_hash=commit_hash,
            candidate_paths=candidate_paths,
            commit_date=commit_date,
            window_days_list=window_days_list,
            logger=logger,
            hash_emails=hash_emails,
            commit_label=commit_label
        )
        
        if not records:
            return ([], f"NO_RECORDS: {candidate_paths[0] if candidate_paths else 'unknown'} at {commit_hash[:12]}")
        
        return (records, None)
    except Exception as e:
        return ([], f"EXCEPTION: {candidate_paths[0] if candidate_paths else 'unknown'}: {str(e)}")


def extract_ownership_for_file(
    repo_path: str,
    commit_hash: str,
    candidate_paths: List[str],
    commit_date: datetime,
    window_days_list: List[int],
    logger: logging.Logger,
    hash_emails: bool = True,
    commit_label: Optional[str] = None
) -> List[Dict]:
    """
    Extract ownership information for a single file.
    
    Args:
        repo_path: Path to git repository
        commit_hash: Anchor commit hash
        candidate_paths: Possible file paths to try
        commit_date: Date of anchor commit
        window_days_list: List of window sizes
        logger: Logger instance
        hash_emails: Whether to hash developer emails
        commit_label: 'VCC' or 'FC' (from new schema)
    
    Returns:
        List of ownership records (one per developer per window)
    """
    records = []
    
    # Resolve file path at this commit
    file_path = resolve_path_at_commit(
        repo_path, commit_hash, candidate_paths, logger
    )
    
    if not file_path:
        logger.debug(f"Could not resolve path for {candidate_paths} at {commit_hash[:8]}")
        return records
    
    # Get blame at the commit (ownership AT anchor)
    ownership = run_git_blame(repo_path, commit_hash, file_path, logger)
    
    if not ownership:
        logger.debug(f"No blame data for {file_path} at {commit_hash}")
        return records
    
    total_lines = sum(ownership.values())
    
    if total_lines == 0:
        return records
    
    # For each window size
    for window_days in window_days_list:
        # Calculate window boundaries
        if commit_date:
            window_end = commit_date
            window_start = commit_date - timedelta(days=window_days)
        else:
            window_end = None
            window_start = None
        
        # Get activity in this window (activity BEFORE anchor)
        activity = get_activity_in_window(
            repo_path, file_path, commit_date, window_days, logger
        ) if commit_date else {}
        
        # Combine all developers (from both ownership and activity)
        all_devs = set(ownership.keys()) | set(activity.keys())
        
        for email in all_devs:
            lines_owned = ownership.get(email, 0)
            dev_activity = activity.get(email, {'commits': 0, 'lines_added': 0, 'lines_deleted': 0})
            
            # Skip if no ownership and no activity
            if lines_owned == 0 and dev_activity['commits'] == 0:
                continue
            
            # Hash email for privacy
            dev_id = hash_dev_id(email) if hash_emails else email
            
            records.append({
                'file_id': f"{commit_hash}_{os.path.basename(file_path)}",
                'commit_hash': commit_hash,
                'commit_label': commit_label,  # VCC or FC
                'file_path': file_path,
                'window_days': window_days,
                'window_start': window_start.isoformat() if window_start else None,
                'window_end': window_end.isoformat() if window_end else None,
                'dev_id': dev_id,
                'dev_email': email,  # Raw email for research
                'ownership_ratio': lines_owned / total_lines if total_lines > 0 else 0,
                'lines_owned': lines_owned,
                'edits_in_window': dev_activity['commits'],
                'lines_added_in_window': dev_activity['lines_added'],
                'lines_deleted_in_window': dev_activity['lines_deleted'],
                'total_lines': total_lines,
                'total_devs': len(all_devs),  # Total unique developers
            })
    
    return records


def process_repository(
    repo_url: str,
    files_to_process: List[FileToProcess],
    temp_dir: str,
    window_days_list: List[int],
    logger: logging.Logger,
    hash_emails: bool = True,
    num_workers: int = 1
) -> List[Dict]:
    """
    Process all files for a single repository.
    
    Args:
        repo_url: URL of the repository
        files_to_process: List of files to extract ownership for
        temp_dir: Directory for temporary clones
        window_days_list: List of window sizes in days
        logger: Logger instance
        hash_emails: Whether to hash developer emails
        num_workers: Number of parallel workers for file processing
    
    Returns:
        List of ownership records
    """
    all_records = []
    
    # Create temp directory for this repo
    repo_name = repo_url.split('/')[-1].replace('.git', '')
    repo_path = os.path.join(temp_dir, repo_name)
    
    try:
        # Clone repository
        cloned_path = clone_repo(repo_url, repo_path, logger)
        if cloned_path is None:
            return all_records
        
        # Log sample of files to process for debugging
        if files_to_process:
            sample = files_to_process[0]
            logger.info(f"  Sample file: {sample.file_path} at {sample.commit_hash[:12]}")
            
            # Verify first commit exists in cloned repo
            if verify_commit_exists(repo_path, sample.commit_hash):
                logger.info(f"  ✓ Commit {sample.commit_hash[:12]} exists in repo")
            else:
                logger.warning(f"  ✗ Commit {sample.commit_hash[:12]} NOT found in repo!")
        
        # Prepare work items for parallel processing
        work_items = []
        for file_info in files_to_process:
            candidate_paths = [file_info.file_path]
            # Convert datetime to ISO string for pickling
            commit_date_iso = file_info.commit_date.isoformat() if file_info.commit_date else None
            
            work_items.append((
                repo_path,
                file_info.commit_hash,
                candidate_paths,
                commit_date_iso,
                window_days_list,
                hash_emails,
                file_info.commit_label  # VCC or FC
            ))
        
        # Track statistics
        files_processed = 0
        files_failed = 0
        errors_sample = []  # Keep first few errors for debugging
        
        # Process files
        if num_workers > 1 and len(work_items) > 1:
            # Parallel processing
            logger.info(f"  Processing {len(work_items)} files with {num_workers} workers")
            
            # Use ProcessPoolExecutor for CPU-bound git operations
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = {executor.submit(_process_single_file_worker, item): i 
                          for i, item in enumerate(work_items)}
                
                completed = 0
                for future in as_completed(futures):
                    try:
                        records, error = future.result(timeout=300)  # 5 min timeout per file
                        all_records.extend(records)
                        files_processed += 1
                        if error:
                            errors_sample.append(error)
                        if not records:
                            files_failed += 1
                    except Exception as e:
                        files_failed += 1
                        errors_sample.append(f"Future exception: {e}")
                    
                    completed += 1
                    if completed % 50 == 0:
                        logger.info(f"  Completed {completed}/{len(work_items)} files")
        else:
            # Sequential processing (for small batches or single worker)
            for i, (repo_path_item, commit_hash, candidate_paths, commit_date_iso, 
                    window_days_list_item, hash_emails_item, commit_label_item) in enumerate(work_items):
                
                if (i + 1) % 10 == 0:
                    logger.info(f"  Processing file {i + 1}/{len(work_items)}")
                
                try:
                    commit_date = datetime.fromisoformat(commit_date_iso) if commit_date_iso else None
                    records = extract_ownership_for_file(
                        repo_path=repo_path_item,
                        commit_hash=commit_hash,
                        candidate_paths=candidate_paths,
                        commit_date=commit_date,
                        window_days_list=window_days_list_item,
                        logger=logger,
                        hash_emails=hash_emails_item,
                        commit_label=commit_label_item
                    )
                    all_records.extend(records)
                    files_processed += 1
                    if not records:
                        files_failed += 1
                        errors_sample.append(f"{candidate_paths[0]}: no records (path/blame failed)")
                except Exception as e:
                    files_failed += 1
                    errors_sample.append(f"{candidate_paths[0]}: {e}")
                    logger.error(f"Error processing file: {e}")
                    continue
        
        # Log summary for this repo
        if files_failed > 0:
            logger.warning(f"  {files_failed}/{len(work_items)} files failed to extract")
            if errors_sample:
                # Categorize errors
                commit_not_found = sum(1 for e in errors_sample if 'COMMIT_NOT_FOUND' in str(e))
                no_records = sum(1 for e in errors_sample if 'NO_RECORDS' in str(e))
                exceptions = sum(1 for e in errors_sample if 'EXCEPTION' in str(e))
                logger.warning(f"  Error categories: commit_not_found={commit_not_found}, no_records={no_records}, exceptions={exceptions}")
                logger.warning(f"  Sample errors: {errors_sample[:5]}")
    
    finally:
        # Cleanup
        if os.path.exists(repo_path):
            try:
                shutil.rmtree(repo_path)
            except Exception as e:
                logger.warning(f"Failed to cleanup {repo_path}: {e}")
    
    return all_records


# =============================================================================
# DATA LOADING
# =============================================================================

def load_files_to_process(
    file_info_path: str,
    commit_info_path: str,
    cve_mapping_path: str,
    use_vcc: bool,
    logger: logging.Logger
) -> Dict[str, List[FileToProcess]]:
    """
    Load and organize files to process by repository.
    
    Args:
        file_info_path: Path to file_info.csv
        commit_info_path: Path to commit_info.csv
        cve_mapping_path: Path to cve_fc_vcc_mapping.csv
        use_vcc: If True, use VCC date; otherwise use FC date
        logger: Logger instance
    
    Returns:
        Dict mapping repo_url to list of FileToProcess
    """
    logger.info("Loading input data...")
    
    # Load files
    file_info = pd.read_csv(file_info_path)
    commit_info = pd.read_csv(commit_info_path)
    
    # Check if new schema (has commit_label column)
    has_commit_label = 'commit_label' in file_info.columns
    if has_commit_label:
        logger.info("Detected NEW file_info schema (has commit_label column)")
        logger.info(f"  VCC files: {(file_info['commit_label'] == 'VCC').sum()}")
        logger.info(f"  FC files: {(file_info['commit_label'] == 'FC').sum()}")
    else:
        logger.info("Detected OLD file_info schema (FC files only)")
    
    # Parse dates
    commit_info['author_date'] = pd.to_datetime(commit_info['author_date'], utc=True, errors='coerce')
    
    # Drop duplicate commit hashes (keep first occurrence)
    n_before = len(commit_info)
    commit_info = commit_info.drop_duplicates(subset=['hash'], keep='first')
    n_after = len(commit_info)
    if n_before != n_after:
        logger.info(f"Removed {n_before - n_after} duplicate commit hashes")
    
    # Create lookup for commit info
    commit_lookup = commit_info.set_index('hash')[['author_date', 'repo_url']].to_dict('index')
    
    logger.info(f"Loaded {len(file_info)} files, {len(commit_info)} commits")
    
    # If using VCC, load mapping and get VCC hashes
    if use_vcc and os.path.exists(cve_mapping_path):
        logger.info("Using VCC dates for ownership analysis (anchor = vulnerability introduction)")
        cve_mapping = pd.read_csv(cve_mapping_path)
        
        # Get unique VCC hashes with their FC hashes
        fc_to_vcc = {}
        for _, row in cve_mapping.dropna(subset=['vcc_hash']).iterrows():
            vcc_hash = row['vcc_hash']
            fc_hash = row['fc_hash']
            if pd.notna(vcc_hash) and pd.notna(fc_hash):
                fc_to_vcc[fc_hash] = vcc_hash
        
        logger.info(f"Found {len(fc_to_vcc)} FC->VCC mappings")
    else:
        logger.info("Using FC dates for ownership analysis (anchor = vulnerability fix)")
        fc_to_vcc = {}
    
    # Organize by repository
    files_by_repo: Dict[str, List[FileToProcess]] = defaultdict(list)
    skipped = 0
    skipped_reasons = defaultdict(int)
    
    for _, row in file_info.iterrows():
        commit_hash = row['hash']
        
        # For new schema, get commit_label
        commit_label = row.get('commit_label', None) if has_commit_label else None
        
        # Build candidate paths from available columns
        file_path = None
        for col in ['new_path', 'old_path', 'filename']:
            if col in row and pd.notna(row[col]):
                file_path = row[col]
                break
        
        if not file_path:
            skipped += 1
            skipped_reasons['no_file_path'] += 1
            continue
        
        # Get commit info - now we use the hash directly (works for both VCC and FC)
        if commit_hash not in commit_lookup:
            skipped += 1
            skipped_reasons['not_in_commit_info'] += 1
            continue
        
        commit_data = commit_lookup[commit_hash]
        repo_url = commit_data['repo_url']
        
        if pd.isna(repo_url):
            skipped += 1
            skipped_reasons['no_repo_url'] += 1
            continue
        
        # Use the commit's own date (works for both VCC and FC in new schema)
        commit_date = commit_data['author_date']
        
        files_by_repo[repo_url].append(FileToProcess(
            commit_hash=commit_hash,
            file_path=file_path,
            repo_url=repo_url,
            commit_date=commit_date,
            commit_label=commit_label  # 'VCC' or 'FC' from new schema
        ))
    
    logger.info(f"Organized {sum(len(v) for v in files_by_repo.values())} files across {len(files_by_repo)} repos")
    logger.info(f"Skipped {skipped} files: {dict(skipped_reasons)}")
    
    return files_by_repo


# =============================================================================
# CHECKPOINT MANAGEMENT
# =============================================================================

def save_checkpoint(
    processed_repos: Set[str],
    all_records: List[Dict],
    checkpoint_file: str,
    logger: logging.Logger
):
    """Save checkpoint for resume capability."""
    try:
        checkpoint = {
            'processed_repos': list(processed_repos),
            'record_count': len(all_records),
            'timestamp': datetime.now().isoformat()
        }
        with open(checkpoint_file, 'w') as f:
            json.dump(checkpoint, f)
        logger.debug(f"Checkpoint saved: {len(processed_repos)} repos processed")
    except Exception as e:
        logger.error(f"Failed to save checkpoint: {e}")


def load_checkpoint(checkpoint_file: str, logger: logging.Logger) -> Set[str]:
    """Load checkpoint for resume."""
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, 'r') as f:
                checkpoint = json.load(f)
            processed = set(checkpoint.get('processed_repos', []))
            logger.info(f"Loaded checkpoint: {len(processed)} repos already processed")
            return processed
        except Exception as e:
            logger.warning(f"Failed to load checkpoint: {e}")
    return set()


# =============================================================================
# MAIN EXTRACTION
# =============================================================================

def extract_ownership(
    file_info_path: str,
    commit_info_path: str,
    cve_mapping_path: str,
    output_dir: str,
    temp_dir: str,
    log_dir: str,
    use_vcc: bool,
    window_days_list: List[int],
    max_repos: Optional[int],
    resume: bool,
    hash_emails: bool,
    num_workers: int,
    job_array_index: Optional[int],
    job_array_total: Optional[int],
    logger: logging.Logger
) -> pd.DataFrame:
    """
    Main extraction function.
    
    Args:
        file_info_path: Path to file_info.csv
        commit_info_path: Path to commit_info.csv
        cve_mapping_path: Path to cve_fc_vcc_mapping.csv
        output_dir: Output directory
        temp_dir: Temp directory for clones
        log_dir: Log directory
        use_vcc: Use VCC dates instead of FC dates
        window_days_list: List of window sizes
        max_repos: Maximum repos to process (for testing)
        resume: Resume from checkpoint
        hash_emails: Whether to hash developer emails
        num_workers: Number of parallel workers per repo
        job_array_index: SLURM job array index (0-based)
        job_array_total: Total number of jobs in array
        logger: Logger instance
    
    Returns:
        DataFrame with ownership data
    """
    logger.info("=" * 60)
    logger.info("Starting Ownership Extraction")
    logger.info("=" * 60)
    logger.info(f"Window sizes: {window_days_list} days")
    logger.info(f"Anchor: {'VCC (vulnerability introduced)' if use_vcc else 'FC (vulnerability fixed)'}")
    logger.info(f"Developer IDs: {'hashed (privacy-preserving)' if hash_emails else 'raw emails'}")
    logger.info(f"Parallel workers: {num_workers}")
    
    if job_array_index is not None:
        logger.info(f"Job array: task {job_array_index + 1}/{job_array_total}")
    
    # Create directories
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    
    # Output files - include job array index if using job arrays
    if job_array_index is not None:
        output_file = os.path.join(output_dir, f"ownership_window_{job_array_index}.csv")
        checkpoint_file = os.path.join(output_dir, f"ownership_checkpoint_{job_array_index}.json")
    else:
        output_file = os.path.join(output_dir, "ownership_window.csv")
        checkpoint_file = os.path.join(output_dir, "ownership_checkpoint.json")
    
    # Load files to process
    files_by_repo = load_files_to_process(
        file_info_path, commit_info_path, cve_mapping_path, use_vcc, logger
    )
    
    # Convert to list for indexing
    all_repos = list(files_by_repo.items())
    
    # If using job arrays, select only this job's portion
    if job_array_index is not None and job_array_total is not None:
        # Distribute repos across jobs
        repos_per_job = len(all_repos) // job_array_total
        start_idx = job_array_index * repos_per_job
        
        # Last job takes any remainder
        if job_array_index == job_array_total - 1:
            end_idx = len(all_repos)
        else:
            end_idx = start_idx + repos_per_job
        
        all_repos = all_repos[start_idx:end_idx]
        logger.info(f"Job array slice: repos {start_idx}-{end_idx} ({len(all_repos)} repos)")
    
    # Load checkpoint if resuming
    processed_repos = load_checkpoint(checkpoint_file, logger) if resume else set()
    
    # Load existing results if resuming
    all_records = []
    if resume and os.path.exists(output_file):
        try:
            existing = pd.read_csv(output_file)
            all_records = existing.to_dict('records')
            logger.info(f"Loaded {len(all_records)} existing records")
        except Exception as e:
            logger.warning(f"Failed to load existing results: {e}")
    
    # Filter out already processed repos
    repos_to_process = [
        (url, files) for url, files in all_repos
        if url not in processed_repos
    ]
    
    # Limit repos if specified
    if max_repos is not None:
        repos_to_process = repos_to_process[:max_repos]
    
    logger.info(f"Repos to process: {len(repos_to_process)}")
    
    # Process each repository
    for i, (repo_url, files) in enumerate(repos_to_process):
        logger.info(f"[{i + 1}/{len(repos_to_process)}] Processing {repo_url} ({len(files)} files)")
        
        try:
            records = process_repository(
                repo_url=repo_url,
                files_to_process=files,
                temp_dir=temp_dir,
                window_days_list=window_days_list,
                logger=logger,
                hash_emails=hash_emails,
                num_workers=num_workers
            )
            
            all_records.extend(records)
            processed_repos.add(repo_url)
            
            logger.info(f"  → Extracted {len(records)} ownership records")
            
            # Save checkpoint periodically
            if (i + 1) % 10 == 0:
                # Save intermediate results
                df = pd.DataFrame(all_records)
                df.to_csv(output_file, index=False)
                save_checkpoint(processed_repos, all_records, checkpoint_file, logger)
                logger.info(f"Checkpoint saved: {len(all_records)} total records")
        
        except Exception as e:
            logger.error(f"Failed to process {repo_url}: {e}")
            continue
    
    # Save final results
    df = pd.DataFrame(all_records)
    df.to_csv(output_file, index=False)
    save_checkpoint(processed_repos, all_records, checkpoint_file, logger)
    
    # Summary
    logger.info("=" * 60)
    logger.info("EXTRACTION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total records: {len(df)}")
    logger.info(f"Repos processed: {len(processed_repos)}")
    logger.info(f"Unique files: {df['file_id'].nunique() if not df.empty else 0}")
    logger.info(f"Unique developers: {df['dev_id'].nunique() if not df.empty else 0}")
    logger.info(f"Output file: {output_file}")
    
    # Per-window stats
    if not df.empty:
        logger.info("\nPer-window statistics:")
        for window in window_days_list:
            window_df = df[df['window_days'] == window]
            logger.info(f"  {window}-day window: {len(window_df)} records, {window_df['file_id'].nunique()} files")
    
    return df


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract file ownership windows for vulnerability analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
SEMANTIC DEFINITIONS:
  ownership_ratio:      Blame ownership AT the anchor commit
                        → "Who wrote the code that exists at this point?"
  
  window metrics:       Activity BEFORE the anchor commit  
                        → "Who was modifying this file before the vulnerability?"

PARALLELIZATION:
  --workers N           Use N parallel workers per repository (default: auto)
  --job-array-index I   SLURM job array index (0-based), from $SLURM_ARRAY_TASK_ID
  --job-array-total T   Total jobs in array, splits repos across jobs

Examples:
  # Basic usage with VCC dates (recommended for prediction)
  python ownership_extraction.py --use-vcc

  # Parallel processing with 8 workers
  python ownership_extraction.py --use-vcc --workers 8

  # SLURM job array (10 jobs processing 710 repos = ~71 repos each)
  # In SLURM: #SBATCH --array=0-9
  python ownership_extraction.py --use-vcc --workers 4 \\
      --job-array-index $SLURM_ARRAY_TASK_ID --job-array-total 10

  # Test with limited repos
  python ownership_extraction.py --use-vcc --max-repos 5

  # Resume interrupted extraction
  python ownership_extraction.py --use-vcc --resume
        """
    )
    
    from pathlib import Path as _Path
    _D = _Path(__file__).resolve().parents[1] / "DATA_FINAL"
    parser.add_argument(
        "--file-info",
        default=str(_D / "processed" / "file_info.csv"),
        help="Path to file_info.csv (supports both old and new schema)"
    )
    parser.add_argument(
        "--commit-info",
        default=str(_D / "processed" / "commit_info.csv"),
        help="Path to commit_info.csv"
    )
    parser.add_argument(
        "--cve-mapping",
        default=str(_D / "processed" / "cve_fc_vcc_mapping.csv"),
        help="Path to cve_fc_vcc_mapping.csv"
    )
    parser.add_argument(
        "--output-dir",
        default=str(_D / "ownership"),
        help="Output directory"
    )
    parser.add_argument(
        "--temp-dir",
        default=str(_D / "repo_cache" / "ownership"),
        help="Temp directory for repo clones"
    )
    parser.add_argument(
        "--log-dir",
        default=str(_D / "logs"),
        help="Log directory"
    )
    parser.add_argument(
        "--use-vcc",
        action="store_true",
        help="Use VCC dates instead of FC dates (recommended for prediction)"
    )
    parser.add_argument(
        "--windows",
        type=int,
        nargs='+',
        default=[30, 90, 180],
        help="Window sizes in days (default: 30 90 180)"
    )
    parser.add_argument(
        "--max-repos",
        type=int,
        default=None,
        help="Max repos to process (for testing)"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoint"
    )
    parser.add_argument(
        "--hash-emails",
        action="store_true",
        help="Hash developer emails for privacy (default: keep raw emails)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Number of parallel workers for file processing (default: {DEFAULT_WORKERS})"
    )
    parser.add_argument(
        "--job-array-index",
        type=int,
        default=None,
        help="SLURM job array task ID (0-based). Use $SLURM_ARRAY_TASK_ID"
    )
    parser.add_argument(
        "--job-array-total",
        type=int,
        default=None,
        help="Total number of jobs in SLURM array"
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Handle SLURM environment variables
    job_array_index = args.job_array_index
    job_array_total = args.job_array_total
    
    # Auto-detect from SLURM environment
    if job_array_index is None and 'SLURM_ARRAY_TASK_ID' in os.environ:
        job_array_index = int(os.environ['SLURM_ARRAY_TASK_ID'])
    if job_array_total is None and 'SLURM_ARRAY_TASK_COUNT' in os.environ:
        job_array_total = int(os.environ['SLURM_ARRAY_TASK_COUNT'])
    
    # Validate job array settings
    if (job_array_index is not None) != (job_array_total is not None):
        print("ERROR: Must specify both --job-array-index and --job-array-total, or neither")
        return 1
    
    logger = setup_logging(args.log_dir, args.log_level)
    
    logger.info("Ownership Extraction Script Started")
    logger.info(f"Arguments: {vars(args)}")
    
    try:
        extract_ownership(
            file_info_path=args.file_info,
            commit_info_path=args.commit_info,
            cve_mapping_path=args.cve_mapping,
            output_dir=args.output_dir,
            temp_dir=args.temp_dir,
            log_dir=args.log_dir,
            use_vcc=args.use_vcc,
            window_days_list=args.windows,
            max_repos=args.max_repos,
            resume=args.resume,
            hash_emails=args.hash_emails,
            num_workers=args.workers,
            job_array_index=job_array_index,
            job_array_total=job_array_total,
            logger=logger
        )
        logger.info("Script completed successfully")
        return 0
    
    except Exception as e:
        logger.exception(f"Script failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
