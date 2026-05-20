# clean_release_tags.py
from __future__ import annotations

import pandas as pd
from pathlib import Path

RELEASE_TAG_COLUMNS = [
    'tag_id',
    'tag_name',
    'fc_hash',
    'vcc_hash',
    'created_at',
    'window_since',
    'window_until',
    'matched_anchor',
]

def clean_release_tags_csv(input_csv: str | Path, output_csv: str | Path) -> None:
    df = pd.read_csv(input_csv)

    # Ensure required columns exist
    for col in RELEASE_TAG_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    # Drop extras + reorder
    df_out = df[RELEASE_TAG_COLUMNS]

    df_out.to_csv(output_csv, index=False)

    extras = sorted(set(df.columns) - set(RELEASE_TAG_COLUMNS))
    missing = sorted(set(RELEASE_TAG_COLUMNS) - set(df.columns))
    print(f"Saved: {output_csv}")
    print(f"Extra columns dropped: {extras}")
    print(f"Missing columns added blank: {missing}")

if __name__ == "__main__":
    in_path = Path("release_tag_info_v2.csv")          # old tags file
    out_path = Path("release_tag_info_v3.csv")  # cleaned output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_release_tags_csv(in_path, out_path)
