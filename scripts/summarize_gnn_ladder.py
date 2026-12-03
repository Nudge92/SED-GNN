"""Print the GNN learning curve: one row per training-set size, one yardstick.

Reads every ``gnn_train_summary*.json`` in a model directory plus the pooled
metrics and paired comparisons the report wrote, and lays them out so the
question "data-limited or model-limited?" can be answered from one table.

A rising curve that has not flattened by the largest rung means the model is
starved. A flat curve means more of the same data will not help, and the
architecture (or the features) is the thing to change.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="artifacts/models/<dataset>/<scheme>")
    ap.add_argument("--reports", required=True, help="artifacts/reports/<dataset>/<scheme>")
    args = ap.parse_args()

    mdir, rdir = Path(args.models), Path(args.reports)
    rows = []
    for path in sorted(mdir.glob("gnn_train_summary*.json")):
        d = json.loads(path.read_text())
        hist = d.get("history", {})
        first = next(iter(hist.values()), [])
        rows.append(
            {
                "model": d["model_name"],
                "train_fraction": d.get("train_fraction", 1.0),
                "n_train_used": d.get("n_train_used", d["fold_sizes"].get("train")),
                "n_train_available": d.get("n_train_available"),
                "n_parameters": d["n_parameters"],
                "epochs_run": len(first),
                "best_val_mae": min((h["val_mae"] for h in first), default=float("nan")),
                "first_epoch_val_mae": first[0]["val_mae"] if first else float("nan"),
                "device": d["device"],
                "wall_seconds": round(d["wall_seconds"], 1),
            }
        )
    ladder = pd.DataFrame(rows).sort_values("n_train_used")

    metrics_path = next(
        (p for p in (rdir / "metrics_pooled_all.parquet", rdir / "metrics_pooled.parquet") if p.exists()),
        None,
    )
    if metrics_path is not None:
        met = pd.read_parquet(metrics_path)
        keep = met[met["model"].astype(str).str.startswith(("static_gnn", "static_ligand", "train_median"))]
        cols = [c for c in ("model", "cohort", "fold", "mae_seedmean", "spearman_r_seedmean") if c in keep.columns]
        print("\n== pooled metrics ==")
        print(keep[cols].to_string(index=False))

    comp_path = next(
        (p for p in (rdir / "comparisons_all.parquet", rdir / "comparisons.parquet") if p.exists()), None
    )
    print("\n== learning curve ==")
    print(ladder.to_string(index=False))
    if comp_path is not None:
        comp = pd.read_parquet(comp_path)
        sub = comp[comp["model"].astype(str).str.startswith("static_gnn")]
        cols = [c for c in sub.columns if c in
                ("model", "reference", "fold", "delta_mae", "ci_low", "ci_high",
                 "ci_excludes_zero", "status", "ci_status")]
        print("\n== paired comparisons (GNN rungs) ==")
        print(sub[cols].to_string(index=False) if len(sub) else "(none)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
