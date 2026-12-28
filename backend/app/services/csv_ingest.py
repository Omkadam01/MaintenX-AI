"""
MaintenX AI — Safe CSV Sensor Data Ingestion & Compatibility Validator.

Strict guarantees:
- Validates schema strictly against NASA C-MAPSS 26-column feature layout before
  allowing model inference (incompatible machinery CSVs are rejected safely).
- Checks missing values, non-finite numbers (NaN/Inf), negative/zero cycles,
  duplicate (unit_nr, cycle) rows, and chronological ordering.
- Enforces byte and row caps.
- Processes purely in-memory with zero public persistence or cross-user sharing.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.data.loader import OP_SETTING_COLS, SENSOR_COLS

REQUIRED_COLUMNS: List[str] = ["unit_nr", "cycle"] + OP_SETTING_COLS + SENSOR_COLS
MAX_CSV_ROWS = 500


def validate_csv_payload(csv_text: str, max_bytes: int = 2 * 1024 * 1024) -> Dict[str, Any]:
    raw_bytes = csv_text.encode("utf-8", errors="replace")
    if len(raw_bytes) == 0:
        return {"compatible": False, "errors": ["Uploaded CSV is empty."], "warnings": [], "row_count": 0, "preview": [], "records": []}
    if len(raw_bytes) > max_bytes:
        return {"compatible": False, "errors": [f"CSV exceeds maximum allowed size ({max_bytes} bytes)."], "warnings": [], "row_count": 0, "preview": [], "records": []}

    try:
        df = pd.read_csv(io.StringIO(csv_text))
    except Exception as exc:
        return {"compatible": False, "errors": [f"Failed to parse CSV: {exc}"], "warnings": [], "row_count": 0, "preview": [], "records": []}

    errors: List[str] = []
    warnings: List[str] = []

    if len(df) == 0:
        errors.append("CSV contains header only and zero data rows.")
    if len(df) > MAX_CSV_ROWS:
        errors.append(f"CSV has {len(df)} rows, exceeding the demo limit of {MAX_CSV_ROWS} rows.")

    col_set = set(df.columns)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in col_set]
    extra_cols = [c for c in df.columns if c not in set(REQUIRED_COLUMNS)]

    if missing_cols:
        errors.append(
            f"Incompatible schema: missing {len(missing_cols)} required C-MAPSS columns "
            f"({', '.join(missing_cols[:8])}{'...' if len(missing_cols) > 8 else ''}). "
            "NASA C-MAPSS models MUST NOT be applied to unrelated machinery schemas."
        )
    if extra_cols:
        warnings.append(f"Extra columns will be ignored during model inference: {', '.join(extra_cols[:6])}.")

    if errors:
        return {
            "compatible": False,
            "errors": errors,
            "warnings": warnings,
            "row_count": int(len(df)),
            "column_count": int(len(df.columns)),
            "missing_columns": missing_cols,
            "extra_columns": extra_cols,
            "preview": df.head(5).fillna("").to_dict(orient="records"),
            "records": [],
        }

    # Numeric & finiteness checks
    sub = df[REQUIRED_COLUMNS].copy()
    missing_cells = int(sub.isna().sum().sum())
    if missing_cells > 0:
        errors.append(f"Found {missing_cells} missing/empty cell(s) across required columns.")

    for c in REQUIRED_COLUMNS:
        coerced = pd.to_numeric(sub[c], errors="coerce")
        bad_n = int(coerced.isna().sum() - sub[c].isna().sum())
        if bad_n > 0:
            errors.append(f"Column '{c}' has {bad_n} non-numeric value(s).")
        elif not np.isfinite(coerced.dropna().to_numpy(dtype=np.float64)).all():
            errors.append(f"Column '{c}' contains non-finite (Inf/-Inf) values.")
        sub[c] = coerced

    if not errors:
        if (sub["unit_nr"] < 1).any() or (sub["cycle"] < 1).any():
            errors.append("'unit_nr' and 'cycle' must be positive integers (>= 1).")
        sub["unit_nr"] = sub["unit_nr"].astype(int)
        sub["cycle"] = sub["cycle"].astype(int)

        dups = int(sub.duplicated(subset=["unit_nr", "cycle"]).sum())
        if dups > 0:
            errors.append(f"Detected {dups} duplicate (unit_nr, cycle) record(s).")

        # Chronology check per unit
        unsorted_units = []
        for u, grp in sub.groupby("unit_nr", sort=False):
            cyc = grp["cycle"].to_numpy()
            if len(cyc) > 1 and np.any(cyc[1:] <= cyc[:-1]):
                unsorted_units.append(int(u))
        if unsorted_units:
            warnings.append(f"Rows for engine(s) {unsorted_units[:5]} are not strictly increasing by cycle; they will be sorted stably before causal rolling feature computation.")

    compatible = len(errors) == 0
    return {
        "compatible": compatible,
        "errors": errors,
        "warnings": warnings,
        "row_count": int(len(sub)),
        "column_count": int(len(df.columns)),
        "n_engines": int(sub["unit_nr"].nunique()) if compatible else 0,
        "missing_columns": missing_cols,
        "extra_columns": extra_cols,
        "preview": sub.head(5).fillna("").to_dict(orient="records"),
        "records": sub.to_dict(orient="records") if compatible else [],
        "domain_notice": (
            "Validated against NASA C-MAPSS FD001 feature schema. Predictions are strictly research/decision-support estimates "
            "and must not be extrapolated to unrelated industrial equipment."
        ),
    }
