#!/usr/bin/env python3
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Dict


SKIP_URLS = {
    'https://github.com/torvalds/linux',
    'https://github.com/mjg59/linux',
    'https://github.com/gregkh/linux',
    'https://github.com/ruscur/linux',
}

PRIORITY_REPOS = [
    'https://github.com/libgd/libgd',
    'https://github.com/LibRaw/LibRaw',
    'https://github.com/gpac/gpac',
    'https://github.com/FreeRDP/FreeRDP',
    'https://github.com/libarchive/libarchive',
    'https://github.com/flatpak/flatpak',
    'https://github.com/redis/redis',
    'https://github.com/ImageMagick/ImageMagick',
    'https://github.com/radareorg/radare2',
    'https://github.com/krb5/krb5',
]

JOB_STARTERS = [
    'https://github.com/ImageMagick/ImageMagick',
    'https://github.com/libgd/libgd',
    'https://github.com/gpac/gpac',
    'https://github.com/FreeRDP/FreeRDP',
    'https://github.com/radareorg/radare2',
]


def load_repo_counts(mapping_csv: Path) -> Counter:
    counts = Counter()
    with mapping_csv.open(newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            repo_url = (row.get('repo_url') or '').strip()
            if not repo_url or repo_url in SKIP_URLS:
                continue
            if repo_url.rstrip('/').split('/')[-1].replace('.git', '').lower() == 'linux':
                continue
            counts[repo_url] += 1
    return counts


def balance_repos(counts: Counter, num_jobs: int) -> List[Dict]:
    jobs = [{'weight': 0, 'repos': []} for _ in range(num_jobs)]
    for repo_url, weight in sorted(counts.items(), key=lambda x: (-x[1], x[0])):
        idx = min(range(num_jobs), key=lambda i: (jobs[i]['weight'], len(jobs[i]['repos'])))
        jobs[idx]['repos'].append(repo_url)
        jobs[idx]['weight'] += weight
    jobs = reorder_jobs_for_yield(jobs)
    return jobs


def reorder_jobs_for_yield(jobs: List[Dict]) -> List[Dict]:
    """Ensure each job starts with a known candidate-rich repo, then keep other priority repos near the front."""
    repo_to_job = {}
    for job_idx, job in enumerate(jobs):
        for repo in job['repos']:
            repo_to_job[repo] = job_idx

    for target_job_idx, starter in enumerate(JOB_STARTERS):
        src_job_idx = repo_to_job.get(starter)
        if src_job_idx is None:
            continue
        if src_job_idx != target_job_idx:
            jobs[src_job_idx]['repos'].remove(starter)
            jobs[target_job_idx]['repos'].insert(0, starter)
            repo_to_job[starter] = target_job_idx
        else:
            jobs[target_job_idx]['repos'].remove(starter)
            jobs[target_job_idx]['repos'].insert(0, starter)

    priority_rank = {repo: idx for idx, repo in enumerate(PRIORITY_REPOS)}
    for job in jobs:
        starter = job['repos'][0] if job['repos'] else None
        rest = job['repos'][1:] if starter else job['repos']
        rest = sorted(rest, key=lambda repo: (priority_rank.get(repo, 10**9), repo))
        job['repos'] = ([starter] if starter else []) + rest
    return jobs


def write_repo_lists(run_root: Path, jobs: List[Dict]) -> List[Path]:
    paths = []
    for i, job in enumerate(jobs, start=1):
        path = run_root / f'job_{i:02d}_repos.txt'
        path.write_text('\n'.join(job['repos']) + '\n')
        paths.append(path)
    manifest = [
        {'job_id': i, 'weight': job['weight'], 'repo_count': len(job['repos']), 'repo_file': str(paths[i - 1])}
        for i, job in enumerate(jobs, start=1)
    ]
    (run_root / 'job_manifest.json').write_text(json.dumps(manifest, indent=2))
    return paths


def launch_jobs(args, repo_files: List[Path]) -> List[Dict]:
    jobs_meta = []
    for i, repo_file in enumerate(repo_files, start=1):
        output_dir = args.run_root / f'job_{i:02d}'
        output_dir.mkdir(parents=True, exist_ok=True)
        repos = [line.strip() for line in repo_file.read_text().splitlines() if line.strip()]
        repo_arg = ','.join(repos)
        cmd = [
            'conda', 'run', '-n', args.conda_env,
            'python', str(args.sampler_script),
            '--icvulpp-root', str(args.icvulpp_root),
            '--repo-cache', str(args.repo_cache),
            '--output-dir', str(output_dir),
            '--workers', str(args.workers_per_job),
            '--test-repos', repo_arg,
            '--stop-after-enumeration',
            '--skip-ownership',   # ownership computed post-matching on matched normals only
            '--max-distance', str(args.max_distance),
            '--max-matches-per-repo-per-vcc', str(args.max_matches_per_repo_per_vcc),
        ]
        if args.max_commits_per_repo is not None:
            cmd.extend(['--max-commits-per-repo', str(args.max_commits_per_repo)])
        log_path = output_dir / 'launcher.log'
        with log_path.open('ab') as logf:
            proc = subprocess.Popen(
                cmd,
                stdout=logf,
                stderr=subprocess.STDOUT,
                cwd=args.icvulpp_root,
                start_new_session=True,
            )
        jobs_meta.append({
            'job_id': i,
            'pid': proc.pid,
            'output_dir': str(output_dir),
            'repo_file': str(repo_file),
        })
    (args.run_root / 'launched_jobs.json').write_text(json.dumps(jobs_meta, indent=2))
    return jobs_meta


def count_csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open('r', encoding='utf-8', errors='ignore') as f:
        return max(sum(1 for _ in f) - 1, 0)


def read_sampling_stats(output_dir: Path) -> Dict:
    summary_path = output_dir / 'audit_summary.json'
    if not summary_path.exists():
        return {}
    try:
        return json.loads(summary_path.read_text())
    except Exception:
        return {}


def merge_candidate_rows(job_dirs: List[Path], merged_candidates_path: Path) -> int:
    seen = set()
    rows = []
    header = None
    for job_dir in job_dirs:
        path = job_dir / 'candidates_raw.csv'
        if not path.exists():
            continue
        with path.open(newline='') as f:
            reader = csv.DictReader(f)
            if header is None:
                header = reader.fieldnames
            for row in reader:
                commit_hash = row.get('hash')
                if not commit_hash or commit_hash in seen:
                    continue
                seen.add(commit_hash)
                rows.append(row)
    if header is None:
        return 0
    merged_candidates_path.parent.mkdir(parents=True, exist_ok=True)
    with merged_candidates_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def build_global_match_snapshot(args, jobs_meta: List[Dict]) -> Dict:
    snapshot_dir = args.run_root / '_monitor_global'
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    merged_rows = merge_candidate_rows([Path(job['output_dir']) for job in jobs_meta], snapshot_dir / 'candidates_raw.csv')
    if merged_rows == 0:
        return {'merged_candidate_rows': 0}
    cmd = [
        'conda', 'run', '-n', args.conda_env,
        'python', str(args.sampler_script),
        '--icvulpp-root', str(args.icvulpp_root),
        '--output-dir', str(snapshot_dir),
        '--skip-enumeration',
        '--max-distance', str(args.max_distance),
        '--max-matches-per-repo-per-vcc', str(args.max_matches_per_repo_per_vcc),
    ]
    result = subprocess.run(cmd, cwd=args.icvulpp_root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    stats = read_sampling_stats(snapshot_dir)
    stats['merged_candidate_rows'] = merged_rows
    stats['match_exit_code'] = result.returncode
    return stats


def job_running(pid: int) -> bool:
    return subprocess.run(['kill', '-0', str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def monitor_loop(args) -> None:
    jobs_meta = json.loads((args.run_root / 'launched_jobs.json').read_text())
    monitor_log = args.run_root / 'monitor_snapshots.jsonl'
    while True:
        all_done = True
        snapshot = {
            'ts': int(time.time()),
            'jobs': [],
        }
        for job in jobs_meta:
            output_dir = Path(job['output_dir'])
            running = job_running(job['pid'])
            all_done = all_done and (not running)
            sampler_log = output_dir / 'sample_matched_normals.log'
            launcher_log = output_dir / 'launcher.log'
            log_path = sampler_log if sampler_log.exists() else launcher_log
            last_log_mtime = int(log_path.stat().st_mtime) if log_path.exists() else None
            stats = read_sampling_stats(output_dir)
            snapshot['jobs'].append({
                'job_id': job['job_id'],
                'pid': job['pid'],
                'running': running,
                'repo_count': len([x for x in Path(job['repo_file']).read_text().splitlines() if x.strip()]),
                'done_repos': len(json.loads((output_dir / 'done_repos_candidates.json').read_text())) if (output_dir / 'done_repos_candidates.json').exists() else 0,
                'candidate_rows': count_csv_rows(output_dir / 'candidates_raw.csv'),
                'function_rows': count_csv_rows(output_dir / 'function_info_normal_v2.csv'),
                'file_rows': count_csv_rows(output_dir / 'file_info_normal_v2.csv'),
                'hunk_rows': count_csv_rows(output_dir / 'hunk_info_normal_v2.csv'),
                'ownership_rows': count_csv_rows(output_dir / 'ownership_normal_v2.csv'),
                'last_log_mtime': last_log_mtime,
                'distance_summary': stats.get('distance_summary'),
                'vcc_with_5_matches': stats.get('vcc_with_5_matches'),
                'n_matched_normals_unique': stats.get('n_matched_normals_unique'),
                'n_matched_normals_assignments': stats.get('n_matched_normals_assignments'),
            })
        snapshot['global_match_snapshot'] = build_global_match_snapshot(args, jobs_meta)
        with monitor_log.open('a') as f:
            f.write(json.dumps(snapshot) + '\n')
        if all_done:
            break
        time.sleep(args.monitor_interval_sec)


def parse_args():
    root = Path(__file__).resolve().parents[1]
    thesis_root = root.parent / 'thesis'
    return argparse.ArgumentParser(description='Shard and monitor matched-normal enumeration jobs')


def build_parser():
    root = Path(__file__).resolve().parents[1]
    thesis_root = root.parent / 'thesis'
    data = root / 'DATA_FINAL'
    p = argparse.ArgumentParser(description='Shard and monitor matched-normal enumeration jobs')
    p.add_argument('--icvulpp-root', type=Path, default=root)
    p.add_argument('--mapping-csv', type=Path, default=data / 'processed' / 'cve_fc_vcc_mapping.csv')
    p.add_argument('--sampler-script', type=Path, default=thesis_root / 'scripts/sample_matched_normals.py')
    p.add_argument('--repo-cache', type=Path, default=data / 'repo_cache')
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--num-jobs', type=int, default=5)
    p.add_argument('--workers-per-job', type=int, default=3)
    p.add_argument('--monitor-interval-sec', type=int, default=600)
    p.add_argument('--conda-env', default='icvul++')
    p.add_argument('--max-distance', type=float, default=10.0)
    p.add_argument('--max-matches-per-repo-per-vcc', type=int, default=2)
    p.add_argument('--max-commits-per-repo', type=int, default=None)
    p.add_argument('--launch-only', action='store_true')
    p.add_argument('--monitor-only', action='store_true')
    return p


def main():
    p = build_parser()
    args = p.parse_args()
    args.run_root.mkdir(parents=True, exist_ok=True)

    if args.monitor_only:
        monitor_loop(args)
        return

    counts = load_repo_counts(args.mapping_csv)
    jobs = balance_repos(counts, args.num_jobs)
    repo_files = write_repo_lists(args.run_root, jobs)
    jobs_meta = launch_jobs(args, repo_files)
    if args.launch_only:
        return
    monitor_loop(args)


if __name__ == '__main__':
    main()
