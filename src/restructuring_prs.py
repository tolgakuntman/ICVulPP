# clean_prs.py
from __future__ import annotations

import pandas as pd
from pathlib import Path

PULL_REQUEST_COLUMNS = [
    'pr_id',
    'fc_hash',
    'vcc_hash',
    'pr_url',
    'opened_by_dev_id',
    'closed_by_dev_id',
    'created_at',
    'closed_at',
    'state',
    'title',
    'windows_since',
    'window_until',
    'matched_anchor',
]

RENAME = {
    "window_since": "windows_since",
}

def clean_prs_csv(input_csv: str | Path, output_csv: str | Path) -> None:
    df = pd.read_csv(input_csv)

    # Rename columns to match target schema
    df = df.rename(columns=RENAME)

    # Ensure all required columns exist
    for col in PULL_REQUEST_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    # Drop extras + reorder
    df_out = df[PULL_REQUEST_COLUMNS]

    df_out.to_csv(output_csv, index=False)

    extras = sorted(set(df.columns) - set(PULL_REQUEST_COLUMNS))
    missing = sorted(set(PULL_REQUEST_COLUMNS) - set(df.columns))
    print(f"Saved: {output_csv}")
    print(f"Extra columns dropped: {extras}")
    print(f"Missing columns added blank: {missing}")

if __name__ == "__main__":
    in_path = Path("pr_info_v2.csv")          # <-- your old PR file
    out_path = Path("pull_request_info_v3.csv")  # <-- cleaned output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_prs_csv(in_path, out_path)
