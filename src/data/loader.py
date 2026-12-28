"""
MaintenX AI — NASA C-MAPSS Data Loader & RUL Target Derivation.

Strictly separates raw loading from feature engineering and preserves
official train/test partitions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

OP_SETTING_COLS: List[str] = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS: List[str] = [f"sensor_{i}" for i in range(1, 22)]
INDEX_COLS: List[str] = ["unit_nr", "cycle"]
ALL_RAW_COLS: List[str] = INDEX_COLS + OP_SETTING_COLS + SENSOR_COLS

# Domain descriptions from Saxena et al. (2008) / NASA C-MAPSS documentation
SENSOR_METADATA: Dict[str, Dict[str, str]] = {
    "sensor_1": {"symbol": "T2", "description": "Total temperature at fan inlet", "unit": "°R"},
    "sensor_2": {"symbol": "T24", "description": "Total temperature at LPC outlet", "unit": "°R"},
    "sensor_3": {"symbol": "T30", "description": "Total temperature at HPC outlet", "unit": "°R"},
    "sensor_4": {"symbol": "T50", "description": "Total temperature at LPT outlet", "unit": "°R"},
    "sensor_5": {"symbol": "P2", "description": "Pressure at fan inlet", "unit": "psia"},
    "sensor_6": {"symbol": "P15", "description": "Total pressure in bypass-duct", "unit": "psia"},
    "sensor_7": {"symbol": "P30", "description": "Total pressure at HPC outlet", "unit": "psia"},
    "sensor_8": {"symbol": "Nf", "description": "Physical fan speed", "unit": "rpm"},
    "sensor_9": {"symbol": "Nc", "description": "Physical core speed", "unit": "rpm"},
    "sensor_10": {"symbol": "epr", "description": "Engine pressure ratio (P50/P2)", "unit": "-"},
    "sensor_11": {"symbol": "Ps30", "description": "Static pressure at HPC outlet", "unit": "psia"},
    "sensor_12": {"symbol": "phi", "description": "Ratio of fuel flow to Ps30", "unit": "pps/psi"},
    "sensor_13": {"symbol": "NRf", "description": "Corrected fan speed", "unit": "rpm"},
    "sensor_14": {"symbol": "NRc", "description": "Corrected core speed", "unit": "rpm"},
    "sensor_15": {"symbol": "BPR", "description": "Bypass Ratio", "unit": "-"},
    "sensor_16": {"symbol": "farB", "description": "Burner fuel-air ratio", "unit": "-"},
    "sensor_17": {"symbol": "htBleed", "description": "Bleed Enthalpy", "unit": "-"},
    "sensor_18": {"symbol": "Nf_dmd", "description": "Demanded fan speed", "unit": "rpm"},
    "sensor_19": {"symbol": "PCNfR_dmd", "description": "Demanded corrected fan speed", "unit": "rpm"},
    "sensor_20": {"symbol": "W31", "description": "HPT coolant bleed", "unit": "lbm/s"},
    "sensor_21": {"symbol": "W32", "description": "LPT coolant bleed", "unit": "lbm/s"},
}


def load_cmapss_raw_table(path: Path) -> pd.DataFrame:
    """Load a space-delimited NASA C-MAPSS train/test text file."""
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    # Drop trailing empty columns if any whitespace artifact exists
    if df.shape[1] > len(ALL_RAW_COLS):
        df = df.iloc[:, : len(ALL_RAW_COLS)]
    if df.shape[1] != len(ALL_RAW_COLS):
        raise ValueError(f"{path.name}: expected {len(ALL_RAW_COLS)} columns, got {df.shape[1]}")
    df.columns = ALL_RAW_COLS
    df["unit_nr"] = df["unit_nr"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df.sort_values(["unit_nr", "cycle"]).reset_index(drop=True)


def compute_train_rul(df: pd.DataFrame, rul_cap: int | None = None) -> pd.Series:
    """
    Compute Remaining Useful Life for run-to-failure training engines.

    For each engine u with maximum observed cycle T_u:
        RUL(u, t) = T_u - t
    If rul_cap is provided, clip RUL at [0, rul_cap] (piecewise-linear degradation target).
    NOTE: This uses end-of-life T_u and is ONLY valid as a training/validation TARGET,
    NEVER as an input feature.
    """
    max_cycle = df.groupby("unit_nr")["cycle"].transform("max")
    rul = (max_cycle - df["cycle"]).astype(float)
    if rul_cap is not None:
        rul = np.clip(rul, 0.0, float(rul_cap))
    return pd.Series(rul, index=df.index, name="rul")


def load_subset(raw_dir: Path, subset: str = "FD001", rul_cap: int | None = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train, test, and official test RUL for a single C-MAPSS subset.

    Returns:
        train_df: includes raw columns + 'rul' (and 'rul_uncapped')
        test_df: raw columns ONLY (no RUL attached to prevent accidental leakage)
        test_rul_df: DataFrame with ['unit_nr', 'rul_true', 'rul_true_capped', 'last_cycle']
    """
    train_path = raw_dir / f"train_{subset}.txt"
    test_path = raw_dir / f"test_{subset}.txt"
    rul_path = raw_dir / f"RUL_{subset}.txt"

    for p in (train_path, test_path, rul_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required dataset file: {p}")

    train_df = load_cmapss_raw_table(train_path)
    train_df["rul_uncapped"] = compute_train_rul(train_df, rul_cap=None)
    train_df["rul"] = compute_train_rul(train_df, rul_cap=rul_cap)

    test_df = load_cmapss_raw_table(test_path)

    rul_values = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["rul_true"])
    test_units = sorted(test_df["unit_nr"].unique().tolist())
    if len(rul_values) != len(test_units):
        raise ValueError(
            f"{subset}: mismatch between test engines ({len(test_units)}) and RUL entries ({len(rul_values)})"
        )
    last_cycles = test_df.groupby("unit_nr")["cycle"].max().reindex(test_units).values
    test_rul_df = pd.DataFrame(
        {
            "unit_nr": test_units,
            "last_cycle": last_cycles,
            "rul_true": rul_values["rul_true"].astype(float).values,
        }
    )
    if rul_cap is not None:
        test_rul_df["rul_true_capped"] = np.clip(test_rul_df["rul_true"], 0.0, float(rul_cap))
    else:
        test_rul_df["rul_true_capped"] = test_rul_df["rul_true"]

    return train_df, test_df, test_rul_df
