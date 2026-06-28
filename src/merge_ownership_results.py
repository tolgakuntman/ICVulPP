#!/usr/bin/env python3
"""
Merge Ownership Window Results from Job Array

After running the SLURM job array, use this script to merge
all partial results into a single ownership_window.csv file.

Usage:
    python merge_ownership_results.py
    python merge_ownership_results.py --input-dir data/processed --output ownership_window.csv
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import pandas as pd


def merge_ownership_results(
    input_dir: str,
    output_file: str,
    cleanup: bool = False
) -> pd.DataFrame:
    """
    Merge ownership_window_*.csv files into a single file.
    
    Args:
        input_dir: Directory containing partial results
        output_file: Output file path
        cleanup: Whether to delete partial files after merging
    
    Returns:
        Merged DataFrame
    """
    # Find all partial result files
    pattern = os.path.join(input_dir, "ownership_window_*.csv")
    partial_files = sorted(glob.glob(pattern))
    
    if not partial_files:
        print(f"ERROR: No files matching {pattern}")
        return pd.DataFrame()
    
    print(f"Found {len(partial_files)} partial result files:")
    for f in partial_files:
        print(f"  - {os.path.basename(f)}")
    
    # Load and concatenate
    dfs = []
    total_records = 0
    
    for f in partial_files:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
            total_records += len(df)
            print(f"  Loaded {os.path.basename(f)}: {len(df)} records")
        except Exception as e:
            print(f"  WARNING: Failed to load {f}: {e}")
    
    if not dfs:
        print("ERROR: No data loaded")
        return pd.DataFrame()
    
    # Merge
    merged = pd.concat(dfs, ignore_index=True)
    
    # Remove duplicates (in case of overlapping checkpoints)
    key_cols = ['file_id', 'window_days', 'dev_id']
    before = len(merged)
    merged = merged.drop_duplicates(subset=key_cols, keep='last')
    after = len(merged)
    
    if before != after:
        print(f"Removed {before - after} duplicate records")
    
    # Save
    output_path = os.path.join(input_dir, output_file) if not os.path.isabs(output_file) else output_file
    merged.to_csv(output_path, index=False)
    
    print(f"\n=== MERGE SUMMARY ===")
    print(f"Partial files: {len(partial_files)}")
    print(f"Total records: {len(merged)}")
    print(f"Unique files: {merged['file_id'].nunique()}")
    print(f"Unique developers: {merged['dev_id'].nunique()}")
    print(f"Output: {output_path}")
    
    # Per-window stats
    if 'window_days' in merged.columns:
        print(f"\nPer-window statistics:")
        for window in sorted(merged['window_days'].unique()):
            window_df = merged[merged['window_days'] == window]
            print(f"  {window}-day: {len(window_df)} records, {window_df['file_id'].nunique()} files")
    
    # Cleanup partial files if requested
    if cleanup:
        print(f"\nCleaning up partial files...")
        for f in partial_files:
            try:
                os.remove(f)
                print(f"  Deleted {os.path.basename(f)}")
            except Exception as e:
                print(f"  WARNING: Failed to delete {f}: {e}")
        
        # Also cleanup checkpoint files
        checkpoint_pattern = os.path.join(input_dir, "ownership_checkpoint_*.json")
        for f in glob.glob(checkpoint_pattern):
            try:
                os.remove(f)
                print(f"  Deleted {os.path.basename(f)}")
            except:
                pass
    
    return merged


def main():
    parser = argparse.ArgumentParser(
        description="Merge ownership window results from SLURM job array"
    )
    from pathlib import Path as _Path
    _D = _Path(__file__).resolve().parents[1] / "DATA_FINAL"
    parser.add_argument(
        "--input-dir",
        default=str(_D / "ownership"),
        help="Directory containing partial results"
    )
    parser.add_argument(
        "--output",
        default=str(_D / "ownership" / "ownership_window.csv"),
        help="Output filename"
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete partial files after merging"
    )
    
    args = parser.parse_args()
    
    merge_ownership_results(
        input_dir=args.input_dir,
        output_file=args.output,
        cleanup=args.cleanup
    )


if __name__ == "__main__":
    main()
