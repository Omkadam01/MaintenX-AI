"""
MaintenX AI — Reproducible Dataset Audit & Exploratory Analysis.

Generates JSON statistics and publication-quality matplotlib plots for
NASA C-MAPSS subsets (default: FD001) and writes them to artifacts/eda/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

from src.data.loader import OP_SETTING_COLS, SENSOR_COLS, SENSOR_METADATA, load_subset
from src.data.split import create_engine_grouped_split, save_split_manifest


def audit_subset(raw_dir: Path, subset: str, rul_cap: int, out_dir: Path, manifests_dir: Path, val_fraction: float, seed: int) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df, test_df, test_rul_df = load_subset(raw_dir, subset=subset, rul_cap=rul_cap)

    train_units, val_units = create_engine_grouped_split(
        train_df, val_fraction=val_fraction, random_seed=seed, stratify_by_lifespan_quartile=True
    )
    split_manifest = save_split_manifest(
        manifests_dir / f"split_{subset}.json",
        subset=subset,
        train_units=train_units,
        val_units=val_units,
        train_df=train_df,
        random_seed=seed,
        val_fraction=val_fraction,
    )

    train_lifespans = train_df.groupby("unit_nr")["cycle"].max()
    test_lengths = test_df.groupby("unit_nr")["cycle"].max()

    feature_cols = OP_SETTING_COLS + SENSOR_COLS
    # Compute variance stats on train split ONLY (for leakage-safe feature drop reporting)
    dev_train_only = train_df[train_df["unit_nr"].isin(train_units)]
    sensor_stats: List[Dict] = []
    constant_sensors: List[str] = []
    near_constant_sensors: List[str] = []
    for col in feature_cols:
        s = dev_train_only[col]
        std = float(s.std())
        nuniq = int(s.nunique())
        if std == 0.0 or nuniq <= 1:
            constant_sensors.append(col)
        elif std < 1e-4:
            near_constant_sensors.append(col)
        corr_with_rul = float(dev_train_only[col].corr(dev_train_only["rul"])) if std > 0 else 0.0
        meta = SENSOR_METADATA.get(col, {"symbol": col, "description": col, "unit": "-"})
        sensor_stats.append({
            "column": col,
            "symbol": meta["symbol"],
            "description": meta["description"],
            "unit": meta["unit"],
            "mean": float(s.mean()),
            "std": std,
            "min": float(s.min()),
            "max": float(s.max()),
            "nunique": nuniq,
            "missing": int(train_df[col].isna().sum()),
            "corr_with_rul_capped": corr_with_rul if np.isfinite(corr_with_rul) else 0.0,
        })

    audit = {
        "subset": subset,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_engines": int(train_df["unit_nr"].nunique()),
        "test_engines": int(test_df["unit_nr"].nunique()),
        "missing_values_train": int(train_df[feature_cols].isna().sum().sum()),
        "missing_values_test": int(test_df[feature_cols].isna().sum().sum()),
        "duplicate_rows_train": int(train_df.duplicated(subset=["unit_nr", "cycle"]).sum()),
        "duplicate_rows_test": int(test_df.duplicated(subset=["unit_nr", "cycle"]).sum()),
        "train_lifespan": {
            "min": int(train_lifespans.min()),
            "max": int(train_lifespans.max()),
            "mean": float(train_lifespans.mean()),
            "median": float(train_lifespans.median()),
            "std": float(train_lifespans.std()),
        },
        "test_observed_length": {
            "min": int(test_lengths.min()),
            "max": int(test_lengths.max()),
            "mean": float(test_lengths.mean()),
            "median": float(test_lengths.median()),
        },
        "test_rul_true": {
            "min": float(test_rul_df["rul_true"].min()),
            "max": float(test_rul_df["rul_true"].max()),
            "mean": float(test_rul_df["rul_true"].mean()),
            "median": float(test_rul_df["rul_true"].median()),
        },
        "rul_cap_config": rul_cap,
        "constant_features_train_split": constant_sensors,
        "near_constant_features_train_split": near_constant_sensors,
        "informative_features_train_split": [c for c in feature_cols if c not in constant_sensors and c not in near_constant_sensors],
        "split_manifest": split_manifest,
        "sensor_stats": sensor_stats,
    }

    (out_dir / f"audit_{subset}.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Generate diagnostic plots (clean dark-navy-accented scientific style)
    sns.set_theme(style="whitegrid")

    # 1. Lifespan & sequence length distributions
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].hist(train_lifespans, bins=20, color="#0f766e", alpha=0.85, edgecolor="white")
    axes[0].set_title(f"{subset} Train Engine Lifespans (n={len(train_lifespans)})")
    axes[0].set_xlabel("Cycles to Failure")
    axes[0].set_ylabel("Engines")

    axes[1].hist(test_lengths, bins=20, color="#334155", alpha=0.85, edgecolor="white")
    axes[1].set_title(f"{subset} Test Observed Lengths (n={len(test_lengths)})")
    axes[1].set_xlabel("Observed Cycles")

    axes[2].hist(test_rul_df["rul_true"], bins=20, color="#b45309", alpha=0.85, edgecolor="white")
    axes[2].set_title(f"{subset} Official Test Final RUL")
    axes[2].set_xlabel("True RUL (cycles)")
    plt.tight_layout()
    plt.savefig(out_dir / f"{subset}_distributions.png", dpi=150)
    plt.close(fig)

    # 2. Sensor correlation heatmap (informative sensors only, train split)
    inf_sensors = [c for c in SENSOR_COLS if c not in constant_sensors and c not in near_constant_sensors]
    if inf_sensors:
        corr = dev_train_only[inf_sensors + ["rul"]].corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, annot=False, linewidths=0.5)
        ax.set_title(f"{subset} Sensor Correlation Matrix (Dev Train Split Only)")
        plt.tight_layout()
        plt.savefig(out_dir / f"{subset}_sensor_correlation.png", dpi=150)
        plt.close(fig)

        # 3. Sample degradation trajectories (first 6 informative sensors correlated with RUL)
        top_sensors = sorted(
            [s for s in sensor_stats if s["column"] in inf_sensors],
            key=lambda x: abs(x["corr_with_rul_capped"]),
            reverse=True,
        )[:6]
        sample_units = sorted(dev_train_only["unit_nr"].unique())[:5]
        fig, axes = plt.subplots(2, 3, figsize=(14, 7))
        for ax, sinfo in zip(axes.flat, top_sensors):
            col = sinfo["column"]
            for u in sample_units:
                sub = dev_train_only[dev_train_only["unit_nr"] == u]
                ax.plot(sub["rul_uncapped"], sub[col], alpha=0.7, linewidth=1.2, label=f"E{u}")
            ax.invert_xaxis()
            ax.set_title(f"{col} ({sinfo['symbol']})  r={sinfo['corr_with_rul_capped']:.2f}")
            ax.set_xlabel("Remaining Cycles (→ Failure)")
        plt.suptitle(f"{subset} Sample Engine Degradation Trajectories (Top 6 Correlated Sensors)")
        plt.tight_layout()
        plt.savefig(out_dir / f"{subset}_degradation_trajectories.png", dpi=150)
        plt.close(fig)

    print(f"[audit] Saved audit JSON and plots for {subset} -> {out_dir}")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NASA C-MAPSS exploratory dataset audit.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--subsets", nargs="+", default=["FD001"])
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    raw_dir = Path(cfg["dataset"]["raw_dir"])
    manifests_dir = Path(cfg["dataset"]["manifests_dir"])
    out_dir = Path("artifacts/eda")

    for subset in args.subsets:
        audit_subset(
            raw_dir=raw_dir,
            subset=subset,
            rul_cap=cfg["features"]["rul_cap"],
            out_dir=out_dir,
            manifests_dir=manifests_dir,
            val_fraction=cfg["splitting"]["val_engine_fraction"],
            seed=cfg["splitting"]["random_seed"],
        )


if __name__ == "__main__":
    main()
