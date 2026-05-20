# clean_issues.py
from __future__ import annotations

import pandas as pd
from pathlib import Path

ISSUE_COLUMNS = [
    'issue_id',
    'fc_hash',
    'vcc_hash',
    'opened_by_dev_id',
    'created_at',
    'closed_at',
    'labels',
    'windows_since',
    'window_until',
    'matched_anchor',
]

RENAME = {
    "window_since": "windows_since",
    # if you ever have variants, add them here, e.g.:
    # "repo_url": "repository_url",
}

def clean_issues_csv(input_csv: str | Path, output_csv: str | Path) -> None:
    df = pd.read_csv(input_csv)

    # Rename to match target naming
    df = df.rename(columns=RENAME)

    # Ensure all required columns exist (create missing as empty)
    for col in ISSUE_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    # Drop extras + reorder
    df_out = df[ISSUE_COLUMNS]

    # (Optional) normalize labels to a list-like string (kept as-is by default)
    # df_out["labels"] = df_out["labels"].fillna("").astype(str)

    df_out.to_csv(output_csv, index=False)

    extras = sorted(set(df.columns) - set(ISSUE_COLUMNS))
    missing = sorted(set(ISSUE_COLUMNS) - set(df.columns))
    print(f"Saved: {output_csv}")
    print(f"Extra columns dropped: {extras}")
    print(f"Missing columns added blank: {missing}")

if __name__ == "__main__":
    in_path = Path("issue_info_v2.csv")          # <-- change filename if needed
    out_path = Path("issue_info_v3.csv")  # <-- change filename if needed
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_issues_csv(in_path, out_path)
