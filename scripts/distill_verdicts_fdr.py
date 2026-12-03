#!/usr/bin/env python
"""distill 5축 판정 — 군집 부호 순열검정 + BH-FDR.

2026-11-29 회차의 `distill_verdicts_fdr.csv` 는 저장소 밖 임시 스크립트로
만들어져 재현할 수 없었다(FINAL_AUDIT 항목 A-7). 이 파일이 그 복원이다.

쓰는 법:
    python scripts/distill_verdicts_fdr.py \
        --models artifacts/models/pdbbind_all/cold_protein \
        --features artifacts/features/pdbbind_all \
        --registry artifacts/splits/pdbbind_all_registry.parquet \
        --out artifacts/reports/pdbbind_all/cold_protein/distill_verdicts_fdr.csv

판정 규칙
  · 쌍대 비교: **같은 시스템**의 절대오차 차이만 본다.
  · 군집: 단백질 군집(`protein_group`). 같은 군집은 한 덩어리로 부호를 뒤집는다.
  · 검정통계: **군집 평균의 비가중 평균** (군집마다 Δae 평균을 내고, 그 평균).
    ★ 이것은 ΔMAE(= MAE 차이)가 **아니다.** 2026-11-29 판 CSV 의 `dMAE` 열은
    이 통계였는데 이름이 ΔMAE 였다(FINAL_AUDIT A-8). 두 값을 모두 낸다.
  · 다중비교: 비교 20건을 한 묶음으로 BH-FDR.
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import pandas as pd

# 비교 5축: (이름, 대상 모델, 기준 모델) — ΔMAE < 0 이면 대상이 낫다
AXES = [
    ("1 동적블록", "teacher_dynamic", "teacher_static"),
    ("2 에너지추가", "teacher_sed", "teacher_dynamic"),
    ("3 음성대조", "teacher_sed_SHUFFLED", "teacher_sed"),
    ("4 증류", "student_distilled__teacher_sed", "student_control__teacher_sed"),
    ("5 vs표형최고", "teacher_sed", "static_ligand"),
]
FOLDS = ("test", "external_test")
B = 20_000


def cluster_sign_permutation(delta: np.ndarray, groups: np.ndarray, *, n_perm: int = B,
                             seed: int = 0) -> tuple[float, float, float]:
    """군집 단위로 부호를 뒤집어 양측 p 를 낸다.

    반환 ``(군집평균 통계, 시스템평균 = 참 ΔMAE, p)``.
    """
    codes, inv = np.unique(groups, return_inverse=True)
    cl = np.array([delta[inv == i].mean() for i in range(len(codes))])
    obs = float(cl.mean())
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(codes)))
    stats = (flips * cl).mean(axis=1)
    n_ge = int((np.abs(stats) >= abs(obs) - 1e-15).sum())
    # ★ 관측 통계가 정확히 0 이면 (1+n_perm)/n_perm = 1.00005 가 되어 1 을 넘는다.
    #   추정량 자체는 보수적이라 맞지만, p>1 은 뜻이 없으므로 1 로 자른다.
    return obs, float(delta.mean()), min(1.0, (1 + n_ge) / n_perm)


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg 보정값."""
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    mdir = pathlib.Path(a.models)
    pred = pd.concat([
        pd.read_parquet(mdir / "predictions.parquet"),
        pd.read_parquet(mdir / "distill_predictions.parquet"),
    ], ignore_index=True)
    pred = pred[pred.cohort == "full"]
    pooled = (pred.groupby(["model", "fold", "system_id"], as_index=False)
                  .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
    pooled["ae"] = (pooled.y_true - pooled.y_pred).abs()

    feat = pd.read_parquet(pathlib.Path(a.features) / "features.parquet")[["system_id", "has_md"]]
    audit = pd.read_csv(pathlib.Path(a.features) / "dynamic_nodes_audit.csv")
    # MD 보유 = MD 요약이 있고 리간드 원자 대응이 성공한 시스템
    md_ok = set(feat[feat.has_md.astype(bool)].system_id) & set(audit[audit.status == "ok"].system_id)
    group = pd.read_parquet(a.registry).set_index("system_id").protein_group

    rows = []
    for axis, target, base in AXES:
        for fold in FOLDS:
            t = pooled[(pooled.model == target) & (pooled.fold == fold)].set_index("system_id").ae
            b = pooled[(pooled.model == base) & (pooled.fold == fold)].set_index("system_id").ae
            common = t.index.intersection(b.index)
            for scope in ("전체", "MD보유"):
                ids = common if scope == "전체" else common[common.isin(md_ok)]
                if len(ids) < 10:
                    continue
                delta = (t.loc[ids] - b.loc[ids]).to_numpy(float)
                g = group.loc[ids].to_numpy()
                obs, true_dmae, p = cluster_sign_permutation(delta, g, seed=a.seed)
                rows.append(dict(비교=axis, 범위=scope, fold=fold, n=len(ids),
                                 군집=int(pd.unique(g).size),
                                 군집평균=obs, 참ΔMAE=true_dmae, p=p))
    out = pd.DataFrame(rows)
    out["p_BH"] = bh_fdr(out.p.to_numpy())
    out["BH유의"] = np.where(out.p_BH < 0.05, "YES", "")
    out["방향"] = np.where(out.군집평균 < 0, "개선", "악화")
    out["방향_ΔMAE기준"] = np.where(out.참ΔMAE < 0, "개선", "악화")
    out = out.sort_values("p_BH").reset_index(drop=True)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False))
    print(f"\n비교 {len(out)}건 · BH 유의 {int((out.p_BH < 0.05).sum())}건 → {a.out}")


if __name__ == "__main__":
    main()
