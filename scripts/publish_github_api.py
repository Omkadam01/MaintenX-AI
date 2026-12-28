"""
Publish MaintenX AI directly to GitHub via the authenticated `gh` plugin CLI
(`AGY_ACCOUNT=Omkadam01`) using the Git Data API (blobs -> tree -> commit -> ref).

Requires NO local `git` binary. Strictly excludes secrets, raw datasets, caches,
node_modules, dist, local SQLite/MLflow DBs, and oversized historical artifacts.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

REPO = "Omkadam01/MaintenX-AI"
BRANCH = "main"
ROOT = Path(".")

EXCLUDE_DIRS = {
    "node_modules", "dist", ".dvc", ".pytest_cache", "__pycache__",
    ".git", "mlruns", "mlartifacts",
}
EXCLUDE_FILES = {
    ".coverage", ".env", "mlflow_maintenx.db", "maintenx.db",
    "random_forest.joblib",  # 15.2 MB historical model (reproducible via train.py)
}
EXCLUDE_EXTS = {".pyc", ".pyo", ".db", ".db-journal", ".db-wal", ".db-shm", ".pem", ".key"}

MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB safety cap


def _env() -> Dict[str, str]:
    e = dict(os.environ)
    e["AGY_ACCOUNT"] = "Omkadam01"
    return e


def gh_json(args: List[str], payload: Dict | None = None) -> Dict:
    gh_bin = shutil.which("gh") or "gh.cmd"
    cmd = [gh_bin, "api"] + args
    stdin_file = None
    if payload is not None:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(payload, tf)
            stdin_file = tf.name
        cmd.extend(["--input", stdin_file])
    try:
        res = subprocess.run(cmd, env=_env(), capture_output=True, text=True, check=True)
        return json.loads(res.stdout) if res.stdout.strip() else {}
    finally:
        if stdin_file and Path(stdin_file).exists():
            Path(stdin_file).unlink(missing_ok=True)


def should_include(p: Path) -> bool:
    rel = p.relative_to(ROOT)
    parts = set(rel.parts)
    if parts & EXCLUDE_DIRS:
        return False
    # Exclude raw NASA data files (retrieved reproducibly via src.data.acquire)
    if len(rel.parts) >= 2 and rel.parts[0] == "data" and rel.parts[1] == "raw":
        return False
    # Exclude temporary helper publish script itself? Keep it for transparency!
    # Exclude binary png duplicates in historical or large model artifacts > 2MB
    if p.name in EXCLUDE_FILES or p.suffix.lower() in EXCLUDE_EXTS:
        return False
    if p.stat().st_size > 2 * 1024 * 1024:
        print(f"[skip >2MB] {rel} ({p.stat().st_size:,} bytes)")
        return False
    return True


def main() -> None:
    # 1. Safety check: verify authenticated account is Omkadam01
    user = gh_json(["user"])
    if user.get("login") != "Omkadam01":
        raise RuntimeError(f"ABORT: Expected Omkadam01, got {user.get('login')}")
    print(f"[publish] Verified authenticated GitHub account: {user['login']}")

    # 2. Get current HEAD commit & base tree
    ref = gh_json([f"repos/{REPO}/git/ref/heads/{BRANCH}"])
    parent_sha = ref["object"]["sha"]
    parent_commit = gh_json([f"repos/{REPO}/git/commits/{parent_sha}"])
    base_tree = parent_commit["tree"]["sha"]
    print(f"[publish] Current {BRANCH} HEAD: {parent_sha[:10]}")

    # 3. Collect clean files
    files = sorted([p for p in ROOT.rglob("*") if p.is_file() and should_include(p)])
    print(f"[publish] Uploading {len(files)} clean files as Git blobs...")

    tree_entries = []
    import time
    for i, p in enumerate(files, 1):
        rel_posix = p.relative_to(ROOT).as_posix()
        raw = p.read_bytes()
        blob = None
        for attempt in range(1, 4):
            try:
                blob = gh_json(
                    ["-X", "POST", f"repos/{REPO}/git/blobs"],
                    {"content": base64.b64encode(raw).decode("ascii"), "encoding": "base64"},
                )
                break
            except subprocess.CalledProcessError as exc:
                print(f"[publish] WARN attempt {attempt}/3 failed on {rel_posix}: {exc.stderr[:200] if exc.stderr else exc}")
                if attempt == 3:
                    raise
                time.sleep(2 * attempt)
        tree_entries.append({
            "path": rel_posix,
            "mode": "100644",
            "type": "blob",
            "sha": blob["sha"],
        })
        if i % 20 == 0 or i == len(files):
            print(f"[publish]   uploaded {i}/{len(files)} blobs")

    # 4. Create new tree, commit, and fast-forward main
    tree = gh_json(
        ["-X", "POST", f"repos/{REPO}/git/trees"],
        {"base_tree": base_tree, "tree": tree_entries},
    )
    commit_msg = (
        "Release v2.1.0-rc1: MaintenX AI — Industrial Asset Intelligence & Predictive Maintenance Platform\n\n"
        "- Active served champion: fd001-xgboost-v2.0.0 (XGBRegressor, 3-way 70/15/15 split, SHAP TreeExplainer)\n"
        "- Offline temporal research leader: gru_seq (Kaggle T4 GPU, 14.08 capped test RMSE)\n"
        "- Vectorized NumPy causal FE (18.3x-32.9x faster; HTTP median 31.70 ms, P95 44.55 ms)\n"
        "- CSV ingestion, What-If planner, CSV/HTML/JSON reports, public demo lockdown, rate limiting\n"
        "- 28/28 passing pytest tests, single-service Dockerfile & Render free-tier blueprint"
    )
    commit = gh_json(
        ["-X", "POST", f"repos/{REPO}/git/commits"],
        {"message": commit_msg, "tree": tree["sha"], "parents": [parent_sha]},
    )
    gh_json(
        ["-X", "PATCH", f"repos/{REPO}/git/refs/heads/{BRANCH}"],
        {"sha": commit["sha"], "force": False},
    )
    print(f"[publish] SUCCESS! Commit {commit['sha']} pushed to https://github.com/{REPO}")


if __name__ == "__main__":
    main()
