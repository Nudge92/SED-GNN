"""튜닝 후 모델 비교 — 군집 부호 순열검정 + BH-FDR.

입력
  artifacts/audit/20261130_tuning/tuned_predictions.parquet  (튜닝 후, 시드 0/1/2)
  artifacts/models/pdbbind_all/cold_protein/predictions.parquet (튜닝 전 기준선)
  artifacts/splits/pdbbind_all_registry.parquet  (protein_group)
처리
  시드 평균 → |오차| → 단백질 군집 평균 → 군집 부호 뒤집기 순열 20,000회 → BH-FDR
출력
  artifacts/audit/20261130_tuning/tuned_verdicts.csv
★ test 는 train 과 리간드/단백질 유사도 오염이 있다(FINAL_AUDIT §5) → 탐색적으로만 읽는다.
"""
from __future__ import annotations
import argparse, pathlib
import numpy as np, pandas as pd

B = 20_000
AXES = [
    ("1 튜닝효과",        "tuned_static",           "static_ligand"),
    ("2 MD+en추가(튜닝후)", "tuned_static_md_energy", "tuned_static"),
    ("3 MD추가(튜닝전)",   "static_ligand_md",       "static_ligand"),
    ("4 튜닝효과(전체열)",  "tuned_static_md_energy", "full_tabular"),
]
FOLDS = ("test", "external_test")


def cluster_sign_permutation(delta, groups, *, n_perm=B, seed=0):
    codes, inv = np.unique(groups, return_inverse=True)
    cl = np.array([delta[inv == i].mean() for i in range(len(codes))])
    obs = float(cl.mean())
    rng = np.random.default_rng(seed)
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(cl)))
    stats = (flips * cl).mean(axis=1)
    n_ge = int((np.abs(stats) >= abs(obs) - 1e-15).sum())
    # ★ 관측 통계가 정확히 0 이면 (1+n_perm)/n_perm = 1.00005 가 되어 1 을 넘는다.
    #   추정량 자체는 보수적이라 맞지만, p>1 은 뜻이 없으므로 1 로 자른다.
    return obs, float(delta.mean()), min(1.0, (1 + n_ge) / n_perm), len(cl)


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); run = 1.0
    for k in range(n - 1, -1, -1):
        run = min(run, p[o[k]] * n / (k + 1)); q[o[k]] = run
    return q


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tuned", default="artifacts/audit/20261130_tuning/tuned_predictions.parquet")
    ap.add_argument("--models", default="artifacts/models/pdbbind_all/cold_protein")
    ap.add_argument("--features", default="artifacts/features/pdbbind_all")
    ap.add_argument("--registry", default="artifacts/splits/pdbbind_all_registry.parquet")
    ap.add_argument("--out", default="artifacts/audit/20261130_tuning/tuned_verdicts.csv")
    a = ap.parse_args()

    base = pd.read_parquet(pathlib.Path(a.models) / "predictions.parquet")
    base = base[base.cohort == "full"][["model", "fold", "system_id", "y_true", "y_pred"]]
    tun = pd.read_parquet(a.tuned)[["model", "fold", "system_id", "y_true", "y_pred"]]
    pooled = (pd.concat([base, tun], ignore_index=True)
                .groupby(["model", "fold", "system_id"], as_index=False)
                .agg(y_true=("y_true", "mean"), y_pred=("y_pred", "mean")))
    pooled["ae"] = (pooled.y_true - pooled.y_pred).abs()

    # ★ 세 모델이 같은 구성을 골랐는지(= 예측이 동일한지) 실측으로 확인
    same = []
    for m in ("tuned_static_md", "tuned_static_energy"):
        for fold in ("test", "external_test", "val"):
            x = pooled[(pooled.model == "tuned_static") & (pooled.fold == fold)].set_index("system_id").y_pred
            y = pooled[(pooled.model == m) & (pooled.fold == fold)].set_index("system_id").y_pred
            ids = x.index.intersection(y.index)
            same.append(dict(model=m, fold=fold, n=len(ids),
                             max_abs_diff=float(np.abs(x.loc[ids] - y.loc[ids]).max())))
    same = pd.DataFrame(same)
    print("=== tuned_static 과의 예측 차이 (0 이면 같은 모델) ===")
    print(same.to_string(index=False))

    feat = pd.read_parquet(pathlib.Path(a.features) / "features.parquet")[["system_id", "has_md"]]
    audit = pd.read_csv(pathlib.Path(a.features) / "dynamic_nodes_audit.csv")
    md_ok = set(feat[feat.has_md.astype(bool)].system_id) & set(audit[audit.status == "ok"].system_id)
    group = pd.read_parquet(a.registry).set_index("system_id").protein_group

    rows = []
    for axis, target, bmodel in AXES:
        for fold in FOLDS:
            t = pooled[(pooled.model == target) & (pooled.fold == fold)].set_index("system_id").ae
            b = pooled[(pooled.model == bmodel) & (pooled.fold == fold)].set_index("system_id").ae
            common = t.index.intersection(b.index)
            for scope in ("전체", "MD보유"):
                ids = common if scope == "전체" else common.intersection(md_ok)
                if len(ids) < 10:
                    rows.append(dict(축=axis, fold=fold, 범위=scope, n=len(ids), 군집수=0,
                                     군집평균=np.nan, 참ΔMAE=np.nan, p=np.nan))
                    continue
                d = (t.loc[ids] - b.loc[ids]).to_numpy()
                cm, dmae, p, k = cluster_sign_permutation(d, group.loc[ids].to_numpy())
                rows.append(dict(축=axis, fold=fold, 범위=scope, n=len(ids), 군집수=k,
                                 군집평균=round(cm, 4), 참ΔMAE=round(dmae, 4), p=p))
    out = pd.DataFrame(rows)
    ok = out.p.notna()
    out.loc[ok, "p_BH"] = bh(out.loc[ok, "p"].to_numpy()).round(4)
    out["판정"] = np.where(out.p_BH.isna(), "표본부족",
                   np.where(out.p_BH < 0.05,
                            np.where(out.참ΔMAE < 0, "유의하게 좋아짐", "유의하게 나빠짐"),
                            "구분 안 됨"))
    print("\n=== 판정 (음수 = target 이 base 보다 오차 작음) ===")
    print(out.to_string(index=False))
    p = pathlib.Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p, index=False)
    same.to_csv(p.with_name("tuned_identical_check.csv"), index=False)
    print(f"\n저장 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
