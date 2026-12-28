"""
MaintenX AI — Drift Detector Verification Script.

Compares:
1. Unshifted sample (from official test partition early cycles / dev-train check)
2. Intentionally shifted synthetic scenario (+2.5 sigma offset on key temperature/pressure sensors)
Saves report to artifacts/evaluation/drift_test_report.json.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.data.loader import load_subset
from src.data.split import load_split_manifest
from src.monitoring.drift import evaluate_input_drift


def main(subset: str = "FD001") -> None:
    art_dir = Path("models/artifacts") / subset
    ref = json.loads((art_dir / "drift_reference.json").read_text(encoding="utf-8"))
    train_df, test_df, _ = load_subset(Path("data/raw"), subset=subset, rul_cap=125)
    manifest = load_split_manifest(Path("data/manifests") / f"split_{subset}.json")
    val_df = train_df[train_df["unit_nr"].isin(manifest["val_units"])]

    cols = ref["columns"]
    # Scenario A: Random sample across ALL validation engines (represents i.i.d. fleet mix)
    val_sample = val_df.sample(n=min(1000, len(val_df)), random_state=42)
    cur_unshifted = {c: val_sample[c].to_numpy(dtype=float).tolist() for c in cols}
    report_unshifted = evaluate_input_drift(ref["sample_values"], cur_unshifted)

    # Scenario B: Intentionally shifted scenario (+2.5 sigma drift on 3 key HPC/LPT sensors)
    rng = np.random.default_rng(42)
    cur_shifted = {c: list(v) for c, v in cur_unshifted.items()}
    shifted_sensors = [s for s in ["sensor_4", "sensor_11", "sensor_12"] if s in ref["stats"]]
    for s in shifted_sensors:
        std = max(1e-6, ref["stats"][s]["std"])
        vals = np.asarray(cur_shifted[s], dtype=float)
        cur_shifted[s] = (vals + 2.5 * std + rng.normal(0, 0.1 * std, size=len(vals))).tolist()
    report_shifted = evaluate_input_drift(ref["sample_values"], cur_shifted)

    out = {
        "subset": subset,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "unshifted_validation_check": report_unshifted,
        "intentionally_shifted_scenario": {
            "label": "SYNTHETIC_SHIFT_TEST (+2.5 sigma on " + ", ".join(shifted_sensors) + ")",
            "shifted_sensors": shifted_sensors,
            **report_shifted,
        },
    }
    out_path = Path("artifacts/evaluation/drift_test_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[drift_test] unshifted={report_unshifted['overall_status']} "
        f"(crit={report_unshifted['features_critical']}, warn={report_unshifted['features_warning']}) | "
        f"shifted={report_shifted['overall_status']} "
        f"(crit={report_shifted['features_critical']}, warn={report_shifted['features_warning']})"
    )


if __name__ == "__main__":
    main()
