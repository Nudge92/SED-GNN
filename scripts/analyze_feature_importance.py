#!/usr/bin/env python
"""Feature 중요도 — gain · 그룹 순열 중요도 · TreeSHAP.

★ 순열 중요도는 **val fold** 에서 낸다. test 를 쓰면 그 숫자를 보고 Feature 를
고르게 되고 그게 선택 누수다.
★ SHAP 은 `shap` 패키지를 쓰지 않는다(numpy 2 와 세그폴트 이력). XGBoost 내장
`pred_contribs` 가 같은 TreeSHAP 값을 준다.
"""
from __future__ import annotations

import argparse
import pathlib

import joblib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = ["static_ligand", "static_ligand_md", "static_ligand_energy", "full_tabular"]
GROUPS = ["ecfp4", "st", "lig", "md", "en", "fus", "has"]
N_REPEAT = 5


def group_of(col: str) -> str:
    return col.split("_")[0] if not col.startswith("ecfp4") else "ecfp4"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="artifacts/features/pdbbind_all")
    ap.add_argument("--models", default="artifacts/models/pdbbind_all/cold_protein")
    ap.add_argument("--out", default="artifacts/audit/20261130_features")
    ap.add_argument("--fold", default="val")
    a = ap.parse_args()

    from sedgnn.models.baselines import build_design_matrix

    fdir, mdir = ROOT / a.features, ROOT / a.models
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    feat = pd.read_parquet(fdir / "features.parquet").set_index("system_id")
    z = np.load(fdir / "ecfp4.npz")
    ecfp = {s: b for s, b in zip(z["system_id"], z["bits"])}
    pred = pd.read_parquet(mdir / "predictions.parquet")
    pred = pred[(pred.cohort == "full") & (pred.fold == a.fold)]
    y = pred.groupby("system_id").y_true.mean()
    ids = [s for s in y.index if s in feat.index]
    y = y.loc[ids].to_numpy(float)
    print(f"{a.fold} fold {len(ids):,} 시스템")

    rng = np.random.default_rng(0)
    perm_rows, gain_rows, shap_rows = [], [], []
    for name in MODELS:
        obj = joblib.load(mdir / "fitted" / f"{name}_seed0.joblib")
        fm = obj["fitted"]
        dm = build_design_matrix(feat.loc[ids], fm.spec, ecfp).subset(ids)
        assert list(dm.columns) == list(fm.columns), f"{name}: 열 순서 불일치"
        base = float(np.abs(y - fm.predict(dm)).mean())

        gi = fm.feature_importance()
        gi["group"] = gi.feature.map(group_of)
        g = gi.groupby("group").gain.sum()
        tot = g.sum()
        for grp, v in g.items():
            gain_rows.append(dict(model=name, group=grp, gain=float(v),
                                  gain_share=float(v / tot) if tot else np.nan))

        # TreeSHAP (xgboost 내장) — 그룹별 평균 |기여도|
        booster = fm.model.get_booster()
        import xgboost as xgb
        X = dm.X if fm.preprocessor is None else fm.preprocessor.transform(dm.X)
        contrib = booster.predict(xgb.DMatrix(X, feature_names=[f"f{i}" for i in range(X.shape[1])]),
                                  pred_contribs=True)
        absmean = np.abs(contrib[:, :-1]).mean(axis=0)
        sg = pd.DataFrame({"col": fm.columns, "shap": absmean})
        sg["group"] = sg.col.map(group_of)
        s = sg.groupby("group").shap.sum()
        for grp, v in s.items():
            shap_rows.append(dict(model=name, group=grp, shap_abs_sum=float(v),
                                  shap_share=float(v / s.sum()) if s.sum() else np.nan))

        # 그룹 순열 중요도
        colpos: dict[str, list[int]] = {}
        for i, c in enumerate(fm.columns):
            colpos.setdefault(group_of(c), []).append(i)
        for grp, pos in colpos.items():
            deltas = []
            for _ in range(N_REPEAT):
                Xp = dm.X.copy()
                order = rng.permutation(Xp.shape[0])
                Xp[:, pos] = Xp[np.ix_(order, pos)]
                from sedgnn.models.baselines import DesignMatrix
                dmp = DesignMatrix(Xp, dm.columns, dm.index)
                deltas.append(float(np.abs(y - fm.predict(dmp)).mean()) - base)
            perm_rows.append(dict(model=name, group=grp, n_cols=len(pos),
                                  base_mae=base, delta_mae=float(np.mean(deltas)),
                                  sd=float(np.std(deltas))))
        print(f"  {name:22s} {a.fold} MAE {base:.4f} · 열 {len(fm.columns):,}")

    perm = pd.DataFrame(perm_rows); gain = pd.DataFrame(gain_rows); sh = pd.DataFrame(shap_rows)
    perm.to_csv(out / f"group_permutation_{a.fold}.csv", index=False)
    gain.to_csv(out / "group_gain.csv", index=False)
    sh.to_csv(out / "group_shap.csv", index=False)

    print(f"\n=== 그룹 순열 중요도 ({a.fold} MAE 증가분, 5회 평균) ===")
    print("값이 0 에 가까우면 모델이 그 그룹을 쓰지 않았다는 뜻이다.")
    piv = perm.pivot_table(index="group", columns="model", values="delta_mae")
    print(piv.reindex([g for g in GROUPS if g in piv.index]).to_string(float_format=lambda x: f"{x:+.4f}"))
    print(f"\n=== gain 점유율 ===")
    pg = gain.pivot_table(index="group", columns="model", values="gain_share")
    print(pg.reindex([g for g in GROUPS if g in pg.index]).to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"\n=== TreeSHAP |기여도| 점유율 ===")
    ps = sh.pivot_table(index="group", columns="model", values="shap_share")
    print(ps.reindex([g for g in GROUPS if g in ps.index]).to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
