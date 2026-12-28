"""
MaintenX AI — Reproducible NASA C-MAPSS Dataset Acquisition & Verification.

Downloads the official NASA C-MAPSS zip archive from a trustworthy source,
records provenance metadata (source URL, UTC download timestamp, SHA-256
checksums, usage conditions), extracts raw files without modifying them, and
validates archive contents and schema.

If automated download fails, it prints clear manual acquisition instructions
and exits with a non-zero status WITHOUT fabricating replacement data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import yaml

EXPECTED_FILES = {
    "FD001": ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"],
    "FD002": ["train_FD002.txt", "test_FD002.txt", "RUL_FD002.txt"],
    "FD003": ["train_FD003.txt", "test_FD003.txt", "RUL_FD003.txt"],
    "FD004": ["train_FD004.txt", "test_FD004.txt", "RUL_FD004.txt"],
}

EXPECTED_COLUMNS_COUNT = 26  # unit_nr, cycle, 3 op settings, 21 sensors


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, min_bytes: int = 100, timeout: int = 15) -> bool:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "MaintenX-AI/1.0 (academic predictive maintenance project)"},
    )
    print(f"[acquire] Attempting download from: {url}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                print(f"[acquire] HTTP status {status} from {url}")
                return False
            data = resp.read()
            if len(data) < min_bytes:
                print(f"[acquire] Response too small ({len(data)} bytes); expected >= {min_bytes}.")
                return False
            dest.write_bytes(data)
            print(f"[acquire] Downloaded {len(data):,} bytes -> {dest}")
            return True
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        print(f"[acquire] Failed from {url}: {exc}")
        return False


def validate_text_file(path: Path, is_rul: bool = False) -> Dict:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"File is empty: {path}")
    first_cols = lines[0].split()
    expected = 1 if is_rul else EXPECTED_COLUMNS_COUNT
    if len(first_cols) != expected:
        raise ValueError(f"{path.name}: expected {expected} columns on row 1, got {len(first_cols)}")
    return {
        "file": path.name,
        "rows": len(lines),
        "cols": len(first_cols),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def extract_cmapss_files(zip_path: Path, raw_dir: Path) -> List[Path]:
    extracted: List[Path] = []
    wanted = {fname for files in EXPECTED_FILES.values() for fname in files} | {"readme.txt", "Damage Propagation Modeling.pdf"}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            basename = Path(member).name
            if not basename:
                continue
            # Handle nested zip inside PHM S3 archive if present
            if basename.lower().endswith(".zip"):
                nested_bytes = zf.read(member)
                nested_path = raw_dir / f"_nested_{basename}"
                nested_path.write_bytes(nested_bytes)
                extracted.extend(extract_cmapss_files(nested_path, raw_dir))
                nested_path.unlink(missing_ok=True)
                continue
            if basename in wanted:
                target = raw_dir / basename
                with zf.open(member) as src, target.open("wb") as dst:
                    dst.write(src.read())
                extracted.append(target)
    return extracted


def verify_raw_dir(raw_dir: Path, subsets: List[str]) -> Dict[str, Dict]:
    report: Dict[str, Dict] = {}
    for subset in subsets:
        files = EXPECTED_FILES[subset]
        missing = [f for f in files if not (raw_dir / f).exists()]
        if missing:
            raise FileNotFoundError(f"Subset {subset} missing raw files: {missing}")
        subset_info = {}
        for f in files:
            subset_info[f] = validate_text_file(raw_dir / f, is_rul=f.startswith("RUL_"))
        report[subset] = subset_info
    return report


def print_manual_instructions(raw_dir: Path) -> None:
    print(
        f"""
====================================================================
MANUAL ACQUISITION REQUIRED (NO REPLACEMENT DATA GENERATED)
====================================================================
Automatic download of NASA C-MAPSS failed. Please manually download:
  1. https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data
  2. Or https://c3.ndc.nasa.gov/dashlink/resources/139/

Extract the following files into:
  {raw_dir.resolve()}

Required files for FD001:
  - train_FD001.txt
  - test_FD001.txt
  - RUL_FD001.txt
(And optionally FD002, FD003, FD004 equivalents.)

Then re-run:
  python -m src.data.acquire --verify-only
====================================================================
"""
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Acquire and verify NASA C-MAPSS dataset.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--subsets", nargs="+", default=["FD001", "FD002", "FD003", "FD004"])
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    raw_dir = Path(cfg["dataset"]["raw_dir"])
    manifests_dir = Path(cfg["dataset"]["manifests_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    # Check if already present
    already_present = all(
        (raw_dir / fname).exists()
        for subset in args.subsets
        for fname in EXPECTED_FILES[subset]
    )

    source_used = "local_existing"
    archive_sha256 = None

    if not already_present and not args.verify_only:
        zip_path = raw_dir / "CMAPSSData.zip"
        downloaded = False
        for src in cfg["dataset"]["sources"]:
            src_type = src.get("type", "zip")
            if src_type == "zip":
                if download_file(src["url"], zip_path, min_bytes=100_000):
                    source_used = src["url"]
                    archive_sha256 = sha256_file(zip_path)
                    extracted = extract_cmapss_files(zip_path, raw_dir)
                    print(f"[acquire] Extracted {len(extracted)} files to {raw_dir}")
                    downloaded = True
                    break
            elif src_type == "raw_base":
                base = src["url"].rstrip("/")
                wanted = [f for subset in args.subsets for f in EXPECTED_FILES[subset]]
                all_ok = True
                for fname in wanted:
                    target = raw_dir / fname
                    if target.exists() and target.stat().st_size > 0:
                        continue
                    min_b = 100 if fname.startswith("RUL_") else 100_000
                    if not download_file(f"{base}/{fname}", target, min_bytes=min_b):
                        all_ok = False
                        break
                if all_ok:
                    # Try readme.txt best-effort
                    if not (raw_dir / "readme.txt").exists():
                        download_file(f"{base}/readme.txt", raw_dir / "readme.txt", min_bytes=50)
                    source_used = base
                    downloaded = True
                    break
        if not downloaded:
            print_manual_instructions(raw_dir)
            return 1

    try:
        file_report = verify_raw_dir(raw_dir, args.subsets)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[acquire] Verification failed: {exc}")
        print_manual_instructions(raw_dir)
        return 1

    manifest = {
        "dataset": cfg["dataset"]["name"],
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": source_used,
        "archive_sha256": archive_sha256,
        "usage_conditions": cfg["dataset"]["usage_conditions"],
        "subsets_verified": args.subsets,
        "files": file_report,
    }
    manifest_path = manifests_dir / "dataset_provenance.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[acquire] Verified {len(args.subsets)} subsets. Provenance saved to {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
