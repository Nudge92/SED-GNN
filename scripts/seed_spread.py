#!/usr/bin/env python
"""3시드 안정성 — 시드 간 산포와, 판정이 시드 처리 방식에 따라 바뀌는지.

왜 필요한가
-----------
2026-11-29~30 의 결론은 **GNN 시드 1개**로 냈다. 시드 1개면 "모델 차이"와
"시드 뽑기 운"을 구분할 수 없다. 이 스크립트는 같은 5축 판정을 **두 방식**으로
낸다. 두 방식이 다른 답을 주면 그 사실 자체가 결과다(과거에 실제로 뒤집혔다).

  A. 예측평균  — 시드 3개의 y_pred 를 평균한 뒤 1회 검정 (묶음 20건)
  B. 시드별    — 시드마다 따로 검정 (묶음 60건). 3시드 전부 같은 방향·같은
                 유의 판정이어야 "시드와 무관하다"고 말할 수 있다.

쓰는 법:
    python scripts/seed_spread.py \
        --distill artifacts/audit/20261130_gnn/3seed/distill_predictions.parquet \
        --tabular artifacts/models/pdbbind_all/cold_protein/predictions.parquet \
        --features artifacts/features/pdbbind_all \
        --registry artifacts/splits/pdbbind_all_registry.parquet \
        --out-dir artifacts/audit/20261130_gnn/3seed
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from distill_verdicts_fdr import AXES, FOLDS, bh_fdr, cluster_sign_permutation  # noqa: E402


def load(distill: str, tabular: str) -> pd.DataFrame:
    pred = pd.concat([pd.read_parquet(tabular), pd.read_parquet(distill)], ignore_index=True)
    pred = pred[pred.cohort == "full"].copy()
    pred["ae"] = (pred.y_true - pred.y_pred).abs()
    return pred


def md_cohort(features: str) -> set[str]:
    f = pathlib.Path(features)
    feat = pd.read_parquet(f / "features.parquet")[["system_id", "has_md"]]
    audit = pd.read_csv(f / "dynamic_nodes_audit.csv")
    return set(feat[feat.has_md.astype(bool)].system_id) & set(audit[audit.status == "ok"].system_id)


def verdicts(ae: pd.DataFrame, group: pd.Series, md_ok: set[str], *, by_seed: bool,
             seed: int, axes: list[tuple[str, str, str]] | None = None,
             folds: tuple[str, ...] = FOLDS) -> pd.DataFrame:
    """ae: (model, fold, [seed], system_id, ae) 한 줄씩.

    axes 를 주면 그 비교축을 쓴다(기본은 distill 5축). 다른 스크립트가 같은
    판정 기계를 재사용하도록 뚫어 둔 것이다 — 판정 코드를 복사하면 사본마다
    다르게 틀린다.
    """
    axes = axes if axes is not None else AXES
    keys = ["model", "fold"] + (["seed"] if by_seed else [])
    # ★ 키마다 시스템이 한 번만 나와야 한다. by_seed=False 인데 시드가 남아 있으면
    #   같은 시스템이 3번 들어와 group 과 길이가 어긋난다 — 조용히 틀리지 않도록
    #   여기서 멈춘다. (테스트가 실제로 이 실수를 잡았다.)
    dup = ae.duplicated(subset=keys + ["system_id"]).sum()
    if dup:
        raise ValueError(
            f"{keys} + system_id 에 중복 {dup}행. by_seed={by_seed} 인데 입력이 "
            "시드별로 남아 있지 않은지 확인할 것"
        )
    idx = {k: v.set_index("system_id").ae for k, v in ae.groupby(keys)}
    seeds = sorted(ae.seed.unique()) if by_seed else [None]
    rows = []
    for axis, target, base in axes:
        for fold in folds:
            for s in seeds:
                kt = (target, fold, s) if by_seed else (target, fold)
                kb = (base, fold, s) if by_seed else (base, fold)
                if kt not in idx or kb not in idx:
                    continue
                t, b = idx[kt], idx[kb]
                common = t.index.intersection(b.index)
                for scope in ("전체", "MD보유"):
                    ids = common if scope == "전체" else common[common.isin(md_ok)]
                    if len(ids) < 10:
                        continue
                    delta = (t.loc[ids] - b.loc[ids]).to_numpy(float)
                    g = group.loc[ids].to_numpy()
                    obs, true_dmae, p = cluster_sign_permutation(delta, g, seed=seed)
                    rows.append(dict(비교=axis, 범위=scope, fold=fold,
                                     **({"시드": int(s)} if by_seed else {}),
                                     n=len(ids), 군집=int(pd.unique(g).size),
                                     군집평균=obs, 참ΔMAE=true_dmae, p=p))
    out = pd.DataFrame(rows)
    out["p_BH"] = bh_fdr(out.p.to_numpy())
    out["BH유의"] = np.where(out.p_BH < 0.05, "YES", "")
    out["방향"] = np.where(out.참ΔMAE < 0, "개선", "악화")
    return out.sort_values("p_BH").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--distill", required=True)
    ap.add_argument("--tabular", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    pred = load(a.distill, a.tabular)
    md_ok = md_cohort(a.features)
    group = pd.read_parquet(a.registry).set_index("system_id").protein_group

    # ── 1) 시드별 MAE 와 산포 ────────────────────────────────────────────
    per = (pred.groupby(["model", "fold", "seed"], as_index=False)
               .agg(MAE=("ae", "mean"), n=("ae", "size")))
    per.to_csv(out / "seed_mae.csv", index=False)

    wide = per.pivot_table(index=["model", "fold"], columns="seed", values="MAE")
    wide.columns = [f"시드{c}" for c in wide.columns]
    spread = wide.copy()
    spread["폭"] = wide.max(axis=1) - wide.min(axis=1)
    spread["표준편차"] = wide.std(axis=1, ddof=1)
    # 예측평균 모델의 MAE
    avg = (pred.groupby(["model", "fold", "system_id"], as_index=False)
               .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
    avg["ae"] = (avg.y_true - avg.y_pred).abs()
    spread["예측평균MAE"] = (avg.groupby(["model", "fold"]).ae.mean())
    spread["평균이득"] = spread["예측평균MAE"] - wide.mean(axis=1)
    spread = spread.reset_index()
    spread.to_csv(out / "seed_spread.csv", index=False)

    # ── 2) 판정 두 방식 ──────────────────────────────────────────────────
    ae_avg = avg[["model", "fold", "system_id", "ae"]]
    v_avg = verdicts(ae_avg, group, md_ok, by_seed=False, seed=a.seed)
    v_avg.to_csv(out / "verdicts_predavg.csv", index=False)

    ae_seed = pred[["model", "fold", "seed", "system_id", "ae"]]
    v_seed = verdicts(ae_seed, group, md_ok, by_seed=True, seed=a.seed)
    v_seed.to_csv(out / "verdicts_perseed.csv", index=False)

    # 축·fold·범위별로 3시드가 일치하는가
    agree = (v_seed.groupby(["비교", "범위", "fold"])
                   .agg(방향일치=("방향", lambda s: s.nunique() == 1),
                        유의시드수=("BH유의", lambda s: int((s == "YES").sum())),
                        p_BH최소=("p_BH", "min"), p_BH최대=("p_BH", "max"),
                        ΔMAE최소=("참ΔMAE", "min"), ΔMAE최대=("참ΔMAE", "max"))
                   .reset_index())
    agree.to_csv(out / "verdicts_seed_agreement.csv", index=False)

    # ── 3) 출력 ─────────────────────────────────────────────────────────
    print("── 시드 간 산포 (test · external_test) ──")
    sel = spread[spread.fold.isin(FOLDS)].sort_values(["fold", "model"])
    print(sel.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n── A) 예측평균 판정 (묶음 {len(v_avg)}건) · BH 유의 "
          f"{int((v_avg.p_BH < 0.05).sum())}건 ──")
    print(v_avg.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n── B) 시드별 판정 (묶음 {len(v_seed)}건) · BH 유의 "
          f"{int((v_seed.p_BH < 0.05).sum())}건 ──")
    print(agree.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n산출물 → {out}")


if __name__ == "__main__":
    main()
