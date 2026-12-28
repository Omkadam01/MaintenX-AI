"""
MaintenX AI — Optional PyTorch 1D-CNN / GRU Sequence Model Trainer.

Intended for Linux Docker, Google Colab, or Kaggle (CPU or free T4 GPU).
On the local Windows development host, PyTorch 2.12.1 encountered WinError 1114
(`c10.dll` initialization failure), so this module is kept optional and the main
CPU pipeline uses scikit-learn, XGBoost, LightGBM, and MLPRegressor.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import yaml

from src.data.loader import load_subset
from src.data.split import create_engine_grouped_split, load_split_manifest
from src.evaluation.metrics import compute_regression_metrics
from src.features.engineering import TabularFeaturePipeline, build_causal_sequence_windows


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional PyTorch sequence model (1D-CNN / GRU) for C-MAPSS.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--arch", choices=["cnn1d", "gru"], default="cnn1d")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except Exception as exc:
        raise SystemExit(f"PyTorch is unavailable in this environment: {exc}")

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rul_cap = int(cfg["features"]["rul_cap"])
    seq_len = int(cfg["modeling"]["sequence_length"])
    seed = int(cfg["modeling"]["random_seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[torch_seq] Using device={device}, arch={args.arch}, seq_len={seq_len}")

    train_full, test_raw, test_rul = load_subset(Path(cfg["dataset"]["raw_dir"]), args.subset, rul_cap=rul_cap)
    manifest_path = Path(cfg["dataset"]["manifests_dir"]) / f"split_{args.subset}.json"
    if manifest_path.exists():
        m = load_split_manifest(manifest_path)
        tr_u, va_u = m["train_units"], m["val_units"]
    else:
        tr_u, va_u = create_engine_grouped_split(train_full, cfg["splitting"]["val_engine_fraction"], seed)

    tr_df = train_full[train_full["unit_nr"].isin(tr_u)].copy()
    va_df = train_full[train_full["unit_nr"].isin(va_u)].copy()

    pipe = TabularFeaturePipeline(rolling_windows=list(cfg["features"]["rolling_windows"]), include_cycle=True).fit(tr_df)
    _, tr_feat = pipe.transform_dataframe(tr_df, scale=False)
    _, va_feat = pipe.transform_dataframe(va_df, scale=False)
    _, te_feat = pipe.transform_dataframe(test_raw, scale=False)

    raw_cols = pipe.active_raw_op_cols + pipe.active_raw_sensor_cols
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(tr_feat[raw_cols].to_numpy(dtype=np.float32))

    X_tr, m_tr = build_causal_sequence_windows(tr_feat, raw_cols, sc, seq_len=seq_len)
    X_va, m_va = build_causal_sequence_windows(va_feat, raw_cols, sc, seq_len=seq_len)
    X_te, m_te = build_causal_sequence_windows(te_feat, raw_cols, sc, seq_len=seq_len, last_only=True)

    y_tr = m_tr["rul"].to_numpy(dtype=np.float32)
    y_va = m_va["rul"].to_numpy(dtype=np.float32)
    y_te_df = m_te[["unit_nr"]].merge(test_rul, on="unit_nr", how="inner")
    y_te = y_te_df["rul_true_capped"].to_numpy(dtype=np.float32)

    class CNN1D(nn.Module):
        def __init__(self, n_ch: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(n_ch, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Dropout(0.15),
                nn.Linear(32, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x.transpose(1, 2)).squeeze(-1)

    class GRUReg(nn.Module):
        def __init__(self, n_ch: int) -> None:
            super().__init__()
            self.gru = nn.GRU(n_ch, 64, num_layers=2, batch_first=True, dropout=0.15)
            self.head = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.gru(x)
            return self.head(out[:, -1, :]).squeeze(-1)

    model = (CNN1D(X_tr.shape[2]) if args.arch == "cnn1d" else GRUReg(X_tr.shape[2])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    dl = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=args.batch_size, shuffle=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        if ep % 5 == 0 or ep == args.epochs:
            model.eval()
            with torch.no_grad():
                vp = np.clip(model(torch.from_numpy(X_va).to(device)).cpu().numpy(), 0.0, rul_cap)
            print(f"[torch_seq] epoch {ep:02d}/{args.epochs} val RMSE={compute_regression_metrics(y_va, vp)['rmse']:.2f}")

    model.eval()
    with torch.no_grad():
        tp = np.clip(model(torch.from_numpy(X_te).to(device)).cpu().numpy(), 0.0, rul_cap)
    print("[torch_seq] Official Test (last cycle, capped):", compute_regression_metrics(y_te, tp))


if __name__ == "__main__":
    main()
