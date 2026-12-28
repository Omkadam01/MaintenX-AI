"""
MaintenX AI — Leakage-Safe Engine-Grouped Split Generator.

Splits development engines (from train_FD00X.txt) into train and validation
sets STRICTLY by unit_nr so no engine ever appears in both partitions.
Official test partitions are NEVER touched here.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def create_engine_grouped_split(
    train_df: pd.DataFrame,
    val_fraction: float = 0.20,
    random_seed: int = 42,
    stratify_by_lifespan_quartile: bool = True,
) -> Tuple[List[int], List[int]]:
    """
    Partition unique unit_nr values into disjoint train and validation lists.
    Optionally stratifies by engine lifespan quartile so both splits cover
    short-, medium-, and long-lived engines evenly.
    """
    if not 0.0 < val_fraction < 0.5:
        raise ValueError(f"val_fraction must be in (0, 0.5), got {val_fraction}")

    lifespans = train_df.groupby("unit_nr")["cycle"].max().sort_index()
    rng = np.random.default_rng(random_seed)

    if stratify_by_lifespan_quartile and len(lifespans) >= 16:
        quartiles = pd.qcut(lifespans, q=4, labels=False, duplicates="drop")
        val_units: List[int] = []
        train_units: List[int] = []
        for q in sorted(quartiles.unique()):
            q_units = lifespans.index[quartiles == q].to_numpy(dtype=int)
            q_units = rng.permutation(q_units)
            n_val = max(1, int(round(len(q_units) * val_fraction)))
            val_units.extend(q_units[:n_val].tolist())
            train_units.extend(q_units[n_val:].tolist())
        train_units.sort()
        val_units.sort()
    else:
        all_units = rng.permutation(lifespans.index.to_numpy(dtype=int))
        n_val = max(1, int(round(len(all_units) * val_fraction)))
        val_units = sorted(all_units[:n_val].tolist())
        train_units = sorted(all_units[n_val:].tolist())

    overlap = set(train_units).intersection(set(val_units))
    if overlap:
        raise RuntimeError(f"Data leakage detected! Overlapping engines: {sorted(overlap)}")

    return train_units, val_units


def save_split_manifest(
    manifest_path: Path,
    subset: str,
    train_units: List[int],
    val_units: List[int],
    train_df: pd.DataFrame,
    random_seed: int,
    val_fraction: float,
) -> Dict:
    lifespans = train_df.groupby("unit_nr")["cycle"].max()
    manifest = {
        "subset": subset,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_strategy": "engine_grouped_lifespan_quartile_stratified",
        "random_seed": random_seed,
        "val_fraction_requested": val_fraction,
        "n_train_engines": len(train_units),
        "n_val_engines": len(val_units),
        "n_train_rows": int(train_df["unit_nr"].isin(train_units).sum()),
        "n_val_rows": int(train_df["unit_nr"].isin(val_units).sum()),
        "train_lifespan_mean": float(lifespans.loc[train_units].mean()),
        "val_lifespan_mean": float(lifespans.loc[val_units].mean()),
        "engine_overlap_count": len(set(train_units).intersection(set(val_units))),
        "train_units": train_units,
        "val_units": val_units,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_split_manifest(manifest_path: Path) -> Dict:
    return json.loads(manifest_path.read_text(encoding="utf-8"))
