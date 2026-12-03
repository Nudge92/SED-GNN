#!/usr/bin/env python
"""Phase 3 후반 + Phase 4 — Feature 선별과 하이퍼파라미터를 **val 로만** 고른다.

왜 필요한가 (FINAL_AUDIT C-3): 지금까지 전 모델이 같은 하이퍼파라미터
(`n_estimators=600`, `early_stopping_rounds=50`)를 썼고, 그 결과 실제 쓰인 트리 수가
`static_ligand` 135 vs `static_ligand_md` 35 였다. MD·에너지 열을 더하면 조기 종료가
3.5배 일찍 걸린다. 그 상태의 비교는 **Feature 효과와 모델 용량이 섞여 있다.**
모델마다 따로 튜닝해야 E3/E4/E5 기각이 공정해진다.

규칙
  · 선택은 **val MAE 로만** 한다. test·external 은 고른 뒤 한 번만 본다(탐색적).
  · Feature 선별 기준은 **train fold 통계로만** 만든다(`analyze_features.py` 산출물).
  · 리간드 입력(ECFP4 2048 + lig 12)은 모델 간 동일하게 유지한다.
"""
from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent

MODALITY_SETS = {
    "static":            ("static", "ligand"),
    "static_md":         ("static", "ligand", "md"),
    "static_energy":     ("static", "ligand", "energy"),
    "static_md_energy":  ("static", "ligand", "md", "energy", "fusion"),
}

SEARCH_SPACE = {
    "max_depth": [3, 4, 6, 8],
    "learning_rate": [0.02, 0.05, 0.1],
    "min_child_weight": [1.0, 3.0, 10.0],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.3, 0.6, 0.8],
    "reg_lambda": [1.0, 5.0, 20.0],
}


def feature_variants(stats: pd.DataFrame, dup: pd.DataFrame, columns: list[str]) -> dict[str, np.ndarray]:
    """열 이름 → 유지 마스크. 전부 train fold 통계만으로 만든다."""
    unusable = set(stats[stats.flag.isin(["전량 결측", "상수"])].column)

    # 중복 묶음(연결 성분)에서 대표 1개만 남긴다
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, r in dup.iterrows():
        ra, rb = find(r.a), find(r.b)
        if ra != rb:
            parent[ra] = rb
    seen: set[str] = set()
    redundant: set[str] = set()
    for c in columns:
        if c.startswith("ecfp4"):
            continue
        root = find(c)
        if root in seen:
            redundant.add(c)
        else:
            seen.add(root)

    cols = np.array(columns)
    is_ecfp = np.char.startswith(cols.astype(str), "ecfp4")
    grp = np.array([c.split("_")[0] for c in columns])
    keep_all = np.ones(len(cols), bool)
    keep_usable = ~np.isin(cols, list(unusable))
    keep_nodup = keep_usable & ~np.isin(cols, list(redundant))
    keep_core = keep_nodup & (np.isin(grp, ["st", "lig"]) | is_ecfp)
    keep_core_noecfp = keep_nodup & np.isin(grp, ["st", "lig"])
    return {
        "A_전체": keep_all,
        "B_쓸수있는열만": keep_usable,
        "C_중복제거": keep_nodup,
        "D_핵심만(st+lig+ecfp4)": keep_core,
        "E_지문없이(st+lig)": keep_core_noecfp,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="artifacts/features/pdbbind_all")
    ap.add_argument("--models", default="artifacts/models/pdbbind_all/cold_protein")
    ap.add_argument("--stats", default="artifacts/audit/20261130_features")
    ap.add_argument("--out", default="artifacts/audit/20261130_tuning")
    ap.add_argument("--n-configs", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-rounds", type=int, default=2000)
    ap.add_argument("--early", type=int, default=100)
    a = ap.parse_args()

    import xgboost as xgb
    from sedgnn.models.baselines import ModelSpec, build_design_matrix

    fdir, mdir = ROOT / a.features, ROOT / a.models
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    feat = pd.read_parquet(fdir / "features.parquet").set_index("system_id")
    z = np.load(fdir / "ecfp4.npz")
    ecfp = {s: b for s, b in zip(z["system_id"], z["bits"])}
    pred = pd.read_parquet(mdir / "predictions.parquet")
    pred = pred[(pred.cohort == "full") & (pred.model == "static_ligand")]
    fold_ids = {f: [s for s in sorted(set(d.system_id)) if s in feat.index]
                for f, d in pred.groupby("fold")}
    y_all = pred.groupby("system_id").y_true.mean()
    print("fold 크기:", {k: len(v) for k, v in fold_ids.items()}, flush=True)

    stats = pd.read_csv(ROOT / a.stats / "feature_stats.csv")
    dup = pd.read_csv(ROOT / a.stats / "redundant_pairs.csv")

    rng = np.random.default_rng(0)
    keys = list(SEARCH_SPACE)
    grid = [dict(zip(keys, v)) for v in itertools.product(*[SEARCH_SPACE[k] for k in keys])]
    configs = [grid[i] for i in rng.choice(len(grid), size=min(a.n_configs, len(grid)), replace=False)]
    print(f"탐색 조합 {len(configs)} / 격자 {len(grid)}", flush=True)

    rows = []
    t0 = time.time()
    for mname, mods in MODALITY_SETS.items():
        spec = ModelSpec(name=mname, kind="xgboost", modalities=mods, use_ecfp=True)
        dm_full = build_design_matrix(feat, spec, ecfp)
        pos = {s: i for i, s in enumerate(dm_full.index)}
        variants = feature_variants(stats, dup, list(dm_full.columns))
        idx = {f: np.array([pos[s] for s in ids]) for f, ids in fold_ids.items()}
        yv = {f: y_all.loc[ids].to_numpy(float) for f, ids in fold_ids.items()}

        for vname, keep in variants.items():
            Xtr = dm_full.X[np.ix_(idx["train"], np.where(keep)[0])]
            Xva = dm_full.X[np.ix_(idx["val"], np.where(keep)[0])]
            for ci, cfg in enumerate(configs):
                m = xgb.XGBRegressor(objective="reg:squarederror", tree_method="hist",
                                     n_estimators=a.max_rounds, early_stopping_rounds=a.early,
                                     random_state=0, n_jobs=10, **cfg)
                m.fit(Xtr, yv["train"], eval_set=[(Xva, yv["val"])], verbose=False)
                p = m.predict(Xva)
                rows.append(dict(model=mname, variant=vname, config=ci, n_cols=int(keep.sum()),
                                 best_iter=int(m.best_iteration), seed=0,
                                 val_mae=float(np.abs(yv["val"] - p).mean()), **cfg))
            best = min([r for r in rows if r["model"] == mname and r["variant"] == vname],
                       key=lambda r: r["val_mae"])
            print(f"  {mname:18s} {vname:22s} 열 {int(keep.sum()):5d} "
                  f"최고 val {best['val_mae']:.4f} (trees {best['best_iter']}) "
                  f"경과 {(time.time()-t0)/60:.0f}분", flush=True)

    search = pd.DataFrame(rows)
    search.to_csv(out / "search_val.csv", index=False)

    # 모델별 최적(Feature 구성 + 하이퍼파라미터)을 val 로만 고른다
    chosen = search.loc[search.groupby("model").val_mae.idxmin()].copy()
    print("\n=== val 로 고른 구성 ===", flush=True)
    print(chosen[["model", "variant", "n_cols", "best_iter", "val_mae"] + keys]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)

    final = []
    for _, r in chosen.iterrows():
        spec = ModelSpec(name=r.model, kind="xgboost",
                         modalities=MODALITY_SETS[r.model], use_ecfp=True)
        dm_full = build_design_matrix(feat, spec, ecfp)
        pos = {s: i for i, s in enumerate(dm_full.index)}
        keep = feature_variants(stats, dup, list(dm_full.columns))[r.variant]
        kcols = np.where(keep)[0]
        idx = {f: np.array([pos[s] for s in ids]) for f, ids in fold_ids.items()}
        yv = {f: y_all.loc[ids].to_numpy(float) for f, ids in fold_ids.items()}
        cfg = {k: r[k] for k in keys}
        cfg["max_depth"] = int(cfg["max_depth"])
        for seed in a.seeds:
            m = xgb.XGBRegressor(objective="reg:squarederror", tree_method="hist",
                                 n_estimators=a.max_rounds, early_stopping_rounds=a.early,
                                 random_state=seed, n_jobs=10, **cfg)
            m.fit(dm_full.X[np.ix_(idx["train"], kcols)], yv["train"],
                  eval_set=[(dm_full.X[np.ix_(idx["val"], kcols)], yv["val"])], verbose=False)
            for fold in ["val", "test", "external_test"]:
                p = m.predict(dm_full.X[np.ix_(idx[fold], kcols)])
                for sid, t, pp in zip(fold_ids[fold], yv[fold], p):
                    final.append(dict(model=f"tuned_{r.model}", variant=r.variant, seed=seed,
                                      fold=fold, system_id=sid, y_true=float(t), y_pred=float(pp)))
    fp = pd.DataFrame(final)
    fp.to_parquet(out / "tuned_predictions.parquet", index=False)

    pooled = fp.groupby(["model", "fold", "system_id"], as_index=False).agg(
        y_true=("y_true", "mean"), y_pred=("y_pred", "mean"))
    summary = (pooled.assign(ae=lambda d: (d.y_true - d.y_pred).abs())
                     .groupby(["model", "fold"]).ae.agg(n="size", mae="mean").reset_index())
    print("\n=== 튜닝 후 (시드 3개 예측 평균) ===", flush=True)
    print(summary.pivot_table(index="model", columns="fold", values="mae")
                 .to_string(float_format=lambda x: f"{x:.4f}"), flush=True)
    summary.to_csv(out / "tuned_summary.csv", index=False)
    (out / "chosen.json").write_text(chosen.to_json(orient="records", force_ascii=False, indent=1))
    print(f"\n총 {(time.time()-t0)/60:.0f}분 · 저장 {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
