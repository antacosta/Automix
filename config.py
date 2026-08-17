"""Central configuration. Every other script reads settings through here.

Reads .env if present (simple KEY=VALUE lines, no dependency on python-dotenv)
and falls back to the defaults below. Environment variables already set in
the shell take precedence over .env.
"""

import os
from pathlib import Path


def _load_dotenv(path: str = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


_load_dotenv()

CACHE_DIR = os.environ.get("CACHE_DIR", "cache")
OUT_DIR = os.environ.get("OUT_DIR", "out")
LIBRARY_DIR = os.path.expanduser(os.environ.get("LIBRARY_DIR", "~/Music"))
PORT = int(os.environ.get("PORT", "8420"))
ACOUSTID_KEY = os.environ.get("ACOUSTID_KEY") or None
