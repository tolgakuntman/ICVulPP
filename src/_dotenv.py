"""
Minimal .env loader — zero external dependencies.

Reads <project_root>/.env into os.environ. Real env vars take precedence over
file values (setdefault), so `export GITHUB_TOKEN=...` still wins.
"""
from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(env_path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from .env into os.environ (does not overwrite)."""
    if env_path is None:
        env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)
