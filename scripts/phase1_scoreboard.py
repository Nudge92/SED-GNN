"""Phase 1 — 모든 예측 저장소를 하나의 점수판으로 모으되, 회차를 섞지 않는다.

왜 필요한가
-----------
이 저장소에는 성적이 적힌 집계 파일이 여러 개 있고 **서로 다른 시점의 예측에서
나왔다**. 실측(2026-11-30):

    predictions.parquet          11-29 15:42   (표형 · 복제본 1개 피처)
    gnn_predictions__*.parquet   11-29 12:27   (정적 GNN 사다리 · 시드 1개)
    comparisons_all.parquet      11-29 19:07   ← 집계
    distill_predictions.parquet  11-30 16:36   (GNN·증류 · 시드 3개)
    r3/predictions.parquet       11-30 17:31   (표형 · 복제본 3개 피처)

즉 `comparisons_all.parquet` 은 **시드 3개 증류보다 19시간 오래됐다.** 그 파일을
인용한 문장은 시드 1개 판본의 숫자다. 그래서 이 스크립트는

1. 어느 예측 파일에서 왔는지(`run`)를 **키에 넣어** 한 표로 만들고,
2. 같은 (model, fold) 라도 회차가 다르면 **다른 행으로** 둔다.
   회차를 합치면 "복제본 1개 성적"과 "복제본 3개 성적"이 한 숫자로 섞인다.
3. 시드는 **예측평균과 시드별 둘 다** 싣는다. 한쪽만 쓰면 판정이 뒤집힌다
   (MODEL_COMPARISON §5.5 실측).

하지 않는 것
------------
* 학습·튜닝을 다시 하지 않는다. 기존 예측 parquet 만 읽는다.
* 분할을 다시 만들지 않는다. `artifacts/splits/` 는 읽기만 한다.
* 회차 간 차이를 유의성 판정으로 바꾸지 않는다 — 그건
  `compare_replica_features.py` / `seed_spread.py` 가 짝 비교로 한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sedgnn.evaluation.metrics import bootstrap_metrics, regression_metrics  # noqa: E402

MODELS = ROOT / "artifacts/models"
SPLITS = ROOT / "artifacts/splits"

#: 회차 등록대. 경로·피처 저장소·시드 수를 **적어 두는 게 아니라 측정한다**
#: (seeds 는 파일에서 읽는다). label 은 보고서에 그대로 나간다.
RUNS: list[dict[str, Any]] = [
    dict(
        run="tab_r1",
        label="표형 XGBoost 로스터 · 복제본 1개 피처(md 107열)",
        family="tabular",
        feature_store="pdbbind_all",
        paths=[MODELS / "pdbbind_all/cold_protein/predictions.parquet"],
    ),
    dict(
        run="tab_r3",
        label="표형 XGBoost 로스터 · 복제본 3개 피처(md 212열)",
        family="tabular",
        feature_store="pdbbind_all_r3",
        paths=[MODELS / "pdbbind_all_r3/cold_protein/predictions.parquet"],
    ),
    dict(
        run="gnn_3seed",
        label="SED-GNN 교사·학생 · 시드 3개 · 복제본 1개 동적노드",
        family="gnn",
        feature_store="pdbbind_all",
        paths=[MODELS / "pdbbind_all/cold_protein/distill_predictions.parquet"],
    ),
    dict(
        run="gnn_ladder",
        label="정적 GNN 데이터 사다리(25/50/100%) · 시드 1개",
        family="gnn",
        feature_store="pdbbind_all",
        paths=sorted((MODELS / "pdbbind_all/cold_protein").glob("gnn_predictions__*.parquet")),
    ),
    dict(
        run="gnn_1seed",
        label="SED-GNN 교사·학생 · **시드 1개** 판본(11-29) · mean pooling",
        family="gnn",
        feature_store="pdbbind_all",
        # ★ `audit/20261129_distill/` 과 `audit/20261130_gnn/live_backup_1seed_mean/` 은
        #   바이트까지 같은 파일이다(sha256 2338d01a2650e115). 한 번만 읽는다.
        paths=[ROOT / "artifacts/audit/20261129_distill/distill_predictions.parquet"],
    ),
    dict(
        run="gnn_attention",
        label="SED-GNN · attention pooling · 시드 1개",
        family="gnn",
        feature_store="pdbbind_all",
        paths=[ROOT / "artifacts/audit/20261130_gnn/attention/distill_predictions.parquet"],
    ),
    dict(
        run="tuned",
        label="튜닝 표형 4종(val 320 fit) · 시드 3개",
        family="tabular_tuned",
        feature_store="pdbbind_all",
        paths=[ROOT / "artifacts/audit/20261130_tuning/tuned_predictions.parquet"],
    ),
]

NEEDED = ["model", "fold", "seed", "system_id", "y_true", "y_pred"]


def _rel(path: pathlib.Path) -> str:
    """저장소 안이면 상대경로, 밖이면 그대로. (테스트는 tmp_path 를 쓴다)"""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256(path: pathlib.Path, limit: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(limit):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_runs(runs: list[dict[str, Any]] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """예측 저장소를 하나의 long 표로 읽는다. ``run`` 은 키의 일부다."""
    runs = RUNS if runs is None else runs
    frames, manifest = [], []
    for spec in runs:
        for path in spec["paths"]:
            path = pathlib.Path(path)
            if not path.exists():
                manifest.append({**{k: spec[k] for k in ("run", "label", "family")},
                                 "path": str(path), "status": "없음"})
                continue
            d = pd.read_parquet(path)
            missing = [c for c in NEEDED if c not in d.columns]
            if missing:
                raise ValueError(f"{path.name}: 필수 열 없음 {missing}")
            d = d.copy()
            if "cohort" not in d.columns:
                # 튜닝 저장소는 cohort 를 안 쓴다. full 로 적되 열을 지어내지 않는다
                d["cohort"] = "full"
            d["run"] = spec["run"]
            d["family"] = spec["family"]
            d["feature_store"] = spec["feature_store"]
            d["source_file"] = path.name
            frames.append(d[NEEDED + ["cohort", "run", "family", "feature_store", "source_file"]])
            manifest.append({
                **{k: spec[k] for k in ("run", "label", "family", "feature_store")},
                "path": _rel(path),
                "mtime": pd.Timestamp(path.stat().st_mtime, unit="s", tz="UTC")
                          .tz_convert("Asia/Seoul").strftime("%Y-%m-%d %H:%M"),
                "sha256_16": sha256(path),
                "rows": len(d),
                "n_models": int(d.model.nunique()),
                "n_seeds": int(d.seed.nunique()),
                "folds": ",".join(sorted(map(str, d.fold.unique()))),
                "status": "읽음",
            })
    if not frames:
        raise FileNotFoundError("읽을 예측 파일이 없다")
    long = pd.concat(frames, ignore_index=True)
    long["seed"] = long["seed"].astype(int)
    dup = long.duplicated(subset=["run", "model", "cohort", "fold", "seed", "system_id"]).sum()
    if dup:
        raise ValueError(f"(run,model,cohort,fold,seed,system_id) 중복 {dup}행 — 저장소가 겹쳐 있다")
    return long, pd.DataFrame(manifest)


def check_labels_consistent(long: pd.DataFrame) -> pd.DataFrame:
    """회차가 달라도 같은 시스템의 정답값은 같아야 한다.

    이게 깨지면 회차 비교가 성립하지 않는다(라벨이 바뀐 것). 그래서 조용히
    넘기지 않고 표로 돌려주고, 호출자가 비어 있지 않으면 멈춘다.
    """
    g = long.groupby("system_id")["y_true"].agg(["min", "max", "nunique"])
    bad = g[(g["nunique"] > 1) & ((g["max"] - g["min"]).abs() > 1e-9)]
    return bad.reset_index()


def scoreboard(
    long: pd.DataFrame,
    registry: pd.DataFrame,
    n_bootstrap: int = 2000,
    ci_folds: tuple[str, ...] = ("test", "external_test"),
) -> pd.DataFrame:
    """(run, model, cohort, fold) 마다 예측평균 성적 + 시드 산포."""
    grp = dict(zip(registry.system_id.astype(str), registry.protein_group.astype(str)))
    rows = []
    for (run, model, cohort, fold), sub in long.groupby(["run", "model", "cohort", "fold"]):
        avg = sub.groupby("system_id").agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
        groups = [grp.get(str(s), f"UNKNOWN::{s}") for s in avg.index]
        row: dict[str, Any] = dict(
            run=run, model=model, cohort=cohort, fold=fold,
            family=sub.family.iloc[0], feature_store=sub.feature_store.iloc[0],
            source_file=sub.source_file.iloc[0],
            n_systems=int(len(avg)), n_groups=int(len(set(groups))),
            n_seeds=int(sub.seed.nunique()),
        )
        m = regression_metrics(avg.y_true.to_numpy(float), avg.y_pred.to_numpy(float))
        row.update({f"{k}_predavg": v for k, v in m.items() if k != "n"})
        # 시드별 MAE — 예측평균과 다른 양이다. 둘 다 싣는다
        per_seed = (
            sub.groupby("seed")
            .apply(lambda d: float(np.mean(np.abs(d.y_pred.to_numpy(float) - d.y_true.to_numpy(float)))),
                   include_groups=False)
            .sort_index()
        )
        row["mae_seed_values"] = ";".join(f"{v:.4f}" for v in per_seed)
        row["mae_seedmean"] = float(per_seed.mean())
        row["mae_seedstd"] = float(per_seed.std(ddof=1)) if len(per_seed) > 1 else np.nan
        row["mae_seedmin"] = float(per_seed.min())
        row["mae_seedmax"] = float(per_seed.max())
        row["mae_seedspread"] = float(per_seed.max() - per_seed.min()) if len(per_seed) > 1 else np.nan
        if fold in ci_folds and len(avg) >= 5 and n_bootstrap > 0:
            row.update(bootstrap_metrics(
                avg.y_true.to_numpy(float), avg.y_pred.to_numpy(float), groups,
                metrics=("mae",), n_resamples=n_bootstrap,
            ))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["fold", "cohort", "mae_predavg"]).reset_index(drop=True)


def _md_table(df: pd.DataFrame, nd: int = 4) -> str:
    """pandas.to_markdown 은 tabulate 를 요구한다. 의존성을 늘리지 않고 직접 쓴다."""
    def cell(v: Any) -> str:
        if isinstance(v, float):
            return "—" if not np.isfinite(v) else f"{v:.{nd}f}"
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "|".join(["---"] * len(df.columns)) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, rule, *body])


def _rank_table(sb: pd.DataFrame, fold: str, cohort: str = "full", top: int = 8) -> str:
    sub = sb[(sb.fold == fold) & (sb.cohort == cohort)].head(top)
    if sub.empty:
        return "_해당 fold 없음_\n"
    out = ["| # | 모델 | 회차 | MAE(예측평균) | 95% CI | 시드별 MAE | 시드 폭 | n |",
           "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(sub.itertuples(), 1):
        ci = (f"[{r.mae_ci_low:.3f}, {r.mae_ci_high:.3f}]"
              if "mae_ci_low" in sb.columns and np.isfinite(getattr(r, "mae_ci_low", np.nan)) else "—")
        spread = f"{r.mae_seedspread:.3f}" if np.isfinite(r.mae_seedspread) else f"시드 {r.n_seeds}개"
        out.append(f"| {i} | `{r.model}` | {r.run} | **{r.mae_predavg:.4f}** | {ci} | "
                   f"{r.mae_seed_values} | {spread} | {r.n_systems} |")
    return "\n".join(out) + "\n"


def write_markdown(sb: pd.DataFrame, manifest: pd.DataFrame, out: pathlib.Path, n_bootstrap: int) -> None:
    L = [
        "# Phase 1 통일 점수판 — 회차를 구분한 성적표",
        "",
        "`scripts/phase1_scoreboard.py` 산출. 학습·튜닝은 다시 하지 않았고 **기존 예측 "
        "parquet 만** 읽었다.",
        "",
        "## 1. 입력 (무엇을 읽었나)",
        "",
        "회차를 합치지 않는 이유: 같은 `static_ligand_md` 라도 복제본 1개 피처로 학습한 것과 "
        "3개로 학습한 것은 **다른 모델**이다. 한 숫자로 섞으면 어느 쪽인지 말할 수 없다.",
        "",
        _md_table(manifest.drop(columns=["label"])),
        "",
        f"부트스트랩 재표본 {n_bootstrap:,}회 · 군집 = `protein_group` (행이 아니라 단백질 군집을 "
        "재표본한다).",
        "",
        "## 2. external_test 순위 (가장 방어 가능한 축)",
        "",
        "external 107개는 train 과 리간드 Tanimoto 1.0 **0건** · 단백질 identity ≥0.9 **0건**이다. "
        "★ 단 이 집합은 이미 여러 번 들여다봤으므로 **새로운 독립 테스트셋이 아니다.**",
        "",
        _rank_table(sb, "external_test"),
        "## 3. test 순위 (탐색적 — 유사도 오염 있음)",
        "",
        "test 757개 중 train 과 리간드 Tanimoto 1.0 이 159건 · 단백질 identity ≥0.9 가 45건이다. "
        "그래서 test 순위는 **탐색적**으로만 읽는다.",
        "",
        _rank_table(sb, "test"),
        "## 4. 시드 산포 vs 회차 차이",
        "",
        "효과를 주장하려면 **시드 폭보다 커야** 한다. 아래는 회차별 시드 폭(test, cohort=full).",
        "",
    ]
    sp = (sb[(sb.fold == "test") & (sb.cohort == "full") & sb.mae_seedspread.notna()]
          .groupby(["run", "family"])["mae_seedspread"]
          .agg(n="size", median="median", max="max").reset_index())
    L += [_md_table(sp), "",
          "## 5. 읽을 때의 제한",
          "",
          "1. 회차 간 MAE 차이는 **짝 비교가 아니다** — 유의성은 "
          "`compare_replica_features.py`(저장소끼리)와 `seed_spread.py`(시드별)가 낸다.",
          "2. 유의하지 않다는 것은 **효과가 없다는 증명이 아니다.** 이 표의 n 은 "
          "external 107 · test 757 이고, 그 크기로 검출할 수 있는 차이에는 하한이 있다.",
          "3. `gnn_ladder` 는 시드 1개다. 시드 폭을 낼 수 없으므로 다른 회차와 같은 자신감으로 "
          "읽으면 안 된다.",
          ]
    out.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="artifacts/audit/20261130_phase1")
    ap.add_argument("--n-bootstrap", type=int, default=2000)
    ap.add_argument("--registry", default="artifacts/splits/pdbbind_all_registry.parquet")
    args = ap.parse_args(argv)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    long, manifest = load_runs()
    print(manifest.to_string(index=False))

    bad = check_labels_consistent(long)
    if len(bad):
        bad.to_csv(out / "label_conflicts.csv", index=False)
        raise SystemExit(f"★ 회차 간 정답값 불일치 {len(bad)}개 시스템 — {out/'label_conflicts.csv'}")
    print(f"\n정답값 일관성: 회차 간 불일치 0건 (시스템 {long.system_id.nunique():,}개)")

    registry = pd.read_parquet(ROOT / args.registry)
    sb = scoreboard(long, registry, n_bootstrap=args.n_bootstrap)
    sb.to_csv(out / "scoreboard.csv", index=False)
    manifest.to_csv(out / "runs_manifest.csv", index=False)
    write_markdown(sb, manifest, out / "scoreboard.md", args.n_bootstrap)

    for fold in ("external_test", "test"):
        print(f"\n=== {fold} (cohort=full) 상위 6 ===")
        cols = ["model", "run", "mae_predavg", "mae_seedspread", "n_systems"]
        print(sb[(sb.fold == fold) & (sb.cohort == "full")][cols].head(6)
              .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    (out / "summary.json").write_text(json.dumps({
        "n_runs": int(manifest[manifest.status == "읽음"].run.nunique()),
        "n_rows_scoreboard": int(len(sb)),
        "n_systems": int(long.system_id.nunique()),
        "label_conflicts": 0,
        "n_bootstrap": args.n_bootstrap,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
