"""Lightweight repository secret scanner for GitHub release hygiene."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(".")
SKIP_DIRS = {"node_modules", ".dvc", "__pycache__", ".pytest_cache", "dist", "mlruns", "raw"}
PATTERNS = [
    ("AWS Access Key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("Private Key Header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("OpenAI/Generic sk- token", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("GitHub PAT", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("Hardcoded Bearer JWT", re.compile(r"eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}")),
]

hits = []
scanned = 0
for p in ROOT.rglob("*"):
    if not p.is_file() or any(part in SKIP_DIRS for part in p.parts):
        continue
    if p.suffix.lower() not in {".py", ".ts", ".tsx", ".js", ".json", ".yaml", ".yml", ".md", ".toml", ".env", ".example", ".ps1", ".sh"}:
        continue
    if p.name == "secret_scan.py":
        continue
    scanned += 1
    try:
        text = p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        continue
    for label, pat in PATTERNS:
        if pat.search(text):
            hits.append((str(p), label))

print(f"[secret_scan] Scanned {scanned} text files | findings={len(hits)}")
for f, lbl in hits:
    print(f"  FINDING: {lbl} in {f}")
