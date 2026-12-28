"""Safely extract Kaggle temporal artifacts zip with path-traversal guard and SHA-256 manifest."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

ZIP_PATH = Path(r"C:\Users\Admin\.gemini\antigravity\brain\abab9833-8420-49e0-8b83-93f8dfb6d3fc\.user_uploaded\media_1798392744918_3aea9837.zip")
DEST_DIR = Path(r"C:\Users\Admin\.gemini\antigravity\scratch\maintenx-ai\models\artifacts\FD001\temporal")
DEST_DIR.mkdir(parents=True, exist_ok=True)

manifest = {
    "source_zip": ZIP_PATH.name,
    "zip_bytes": ZIP_PATH.stat().st_size,
    "zip_sha256": hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest(),
    "files": [],
}

with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    for info in zf.infolist():
        name = Path(info.filename).name
        if not name or ".." in info.filename or info.filename.startswith(("/", "\\")):
            raise ValueError(f"Unsafe zip member rejected: {info.filename}")
        data = zf.read(info)
        out = DEST_DIR / name
        out.write_bytes(data)
        h = hashlib.sha256(data).hexdigest()
        manifest["files"].append({"name": name, "bytes": len(data), "sha256": h})
        print(f"[import] {name}: {len(data):,} bytes | sha256={h}")

(DEST_DIR / "import_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"[import] Saved manifest -> {DEST_DIR / 'import_manifest.json'}")
