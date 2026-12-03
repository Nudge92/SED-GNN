#!/usr/bin/env python
"""오류 분석 — 분자 크기·타깃별. EXPERIMENTS "분자 크기/타깃별 오류" 요구 항목.

크기 구간은 **train fold 분위수로** 정한다(test 를 보고 구간을 자르면 그게 누수다).
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = ["train_median", "static_only", "ligand_only", "static_ligand",
          "static_ligand_md", "full_tabular"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="artifacts/features/pdbbind_all")
    ap.add_argument("--models", default="artifacts/models/pdbbind_all/cold_protein")
    ap.add_argument("--out", default="artifacts/audit/20261130_errors")
    a = ap.parse_args()

    fdir, mdir = ROOT / a.features, ROOT / a.models
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    feat = pd.read_parquet(fdir / "features.parquet")
    size_col = next(c for c in ["lig_n_heavy_atoms", "lig_heavy_atoms", "lig_mol_weight"]
                    if c in feat.columns)
    print(f"크기 축: {size_col}")
    size = feat.set_index("system_id")[size_col].astype(float)

    pred = pd.read_parquet(mdir / "predictions.parquet")
    pred = pred[pred.cohort == "full"]
    pooled = (pred.groupby(["model", "fold", "system_id"], as_index=False)
                  .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
    pooled["ae"] = (pooled.y_true - pooled.y_pred).abs()
    pooled["size"] = pooled.system_id.map(size)

    tr = pooled[(pooled.fold == "train") & (pooled.model == "static_ligand")]
    edges = [-np.inf] + [float(tr["size"].quantile(q)) for q in (0.2, 0.4, 0.6, 0.8)] + [np.inf]
    labels = [f"Q{i+1} ({'~' if i == 0 else f'{edges[i]:.0f}~'}"
              f"{'' if i == 4 else f'{edges[i+1]:.0f}'})" for i in range(5)]
    print("train 분위 경계(중원자 수):", [round(e, 1) for e in edges[1:-1]])
    pooled["size_bin"] = pd.cut(pooled["size"], bins=edges, labels=labels)

    rows = []
    for fold in ["test", "external_test"]:
        d = pooled[(pooled.fold == fold) & pooled.model.isin(MODELS)]
        for (m, b), s in d.groupby(["model", "size_bin"], observed=True):
            rows.append(dict(fold=fold, model=m, bin=str(b), n=len(s),
                             mae=float(s.ae.mean()), y_mean=float(s.y_true.mean()),
                             bias=float((s.y_pred - s.y_true).mean())))
    t = pd.DataFrame(rows)
    t.to_csv(out / "error_by_size.csv", index=False)

    for fold in ["test", "external_test"]:
        print(f"\n=== {fold} · 리간드 중원자 수 구간별 MAE ===")
        sub = t[t.fold == fold]
        piv = sub.pivot_table(index="bin", columns="model", values="mae")
        n = sub[sub.model == "static_ligand"].set_index("bin")["n"]
        piv.insert(0, "n", n)
        print(piv.reindex(labels)[["n"] + [m for m in MODELS if m in piv.columns]]
              .to_string(float_format=lambda x: f"{x:.3f}"))
        print("  편향(예측−실측):")
        pb = sub.pivot_table(index="bin", columns="model", values="bias")
        print(pb.reindex(labels)[[m for m in MODELS if m in pb.columns]]
              .to_string(float_format=lambda x: f"{x:+.3f}"))

    # 타깃(단백질 군집)별
    reg = pd.read_parquet(ROOT / "artifacts/splits/pdbbind_all_registry.parquet").set_index("system_id")
    pooled["protein_group"] = pooled.system_id.map(reg.protein_group)
    tgt_rows = []
    for fold in ["test", "external_test"]:
        d = pooled[(pooled.fold == fold) & (pooled.model == "static_ligand")]
        g = d.groupby("protein_group").agg(n=("ae", "size"), mae=("ae", "mean"),
                                           y_sd=("y_true", "std"))
        g = g[g.n >= 5].sort_values("mae", ascending=False)
        for grp, r in g.iterrows():
            tgt_rows.append(dict(fold=fold, protein_group=grp, n=int(r.n),
                                 mae=float(r.mae), y_sd=float(r.y_sd)))
        print(f"\n=== {fold} · 타깃 군집별 (n>=5) 최악 5개 / 최고 5개 — static_ligand ===")
        print(g.head(5).to_string(float_format=lambda x: f"{x:.3f}"))
        print(g.tail(5).to_string(float_format=lambda x: f"{x:.3f}"))
    pd.DataFrame(tgt_rows).to_csv(out / "error_by_target.csv", index=False)
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
