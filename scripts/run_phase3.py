"""Phase 3 — Energy Auxiliary Learning: 에너지를 **입력**이 아니라 **보조 정답**으로.

질문
----
계산된 MM-PBSA 에너지 성분을 **입력 Feature** 로 넣는 것은 이미 해 봤고 무이득이었다
(E2·E4 축, 셔플 대조와 성적 동일). 남은 길은 다른 쓰임이다: 구조만 보는 인코더가
pKd 와 에너지 성분을 **동시에** 맞히도록 배우면, 에너지를 맞히려 애쓰는 과정에서
물리적으로 의미 있는 표현을 얻을 수 있다는 가설(multi-task / auxiliary learning).

네 변종 (같은 구조·같은 코호트·같은 인코더)
---------------------------------------------
| 이름 | λ(보조 가중치) | pKd 없는 복합체 추가 | 보조 정답 섞기 |
|---|---|---|---|
| `p3_aux_off`       | 0        | ✗ | – |
| `p3_aux_on`        | val 선택 | ✓ | ✗ |
| `p3_aux_shuffled`  | val 선택 | ✓ | ✅ **음성 대조** |
| `p3_aux_no_extra`  | val 선택 | ✗ | ✗ |

읽는 법:
* `on` vs `off` = 보조 학습 전체 효과
* `on` vs `shuffled` = 그 효과가 **에너지 정보**에서 온 것인가, 아니면 그냥
  **정규화**(출력을 하나 더 맞히게 해서 과적합이 줄는 것)인가
* `on` vs `no_extra` = pKd 없는 복합체 1,542개를 더 쓴 효과

누출 방지 (사용자 지시 그대로)
------------------------------
* 보조 **정답** 열은 입력에 넣지 않는다 — 겹치면 학습기가 거부한다.
* 보조 전용 시스템은 **train fold 안에서만** 고른다. 분할이 단백질 군집 단위이므로
  평가 군집과 겹치지 않는다. train 밖이면 학습기가 멈춘다.
* λ 는 **validation** 으로만 고른다. test·external 은 마지막에 한 번만 본다.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_phase2 import free_vram_mib, link_cohort_graphs, peak_vram_mib  # noqa: E402
from sedgnn.common.io import ensure_dir, read_parquet, safe_name, write_json  # noqa: E402
from sedgnn.data.splits import load_split  # noqa: E402
from sedgnn.data.targets import build_targets  # noqa: E402
from sedgnn.models.gnn import GnnConfig  # noqa: E402
from sedgnn.training.gnn_trainer import GnnTrainConfig, GraphStore, train_static_gnn  # noqa: E402

FEAT = ROOT / "artifacts/features/pdbbind_all_r3"
PROC = ROOT / "data/processed/pdbbind_all"
SPLITS = ROOT / "artifacts/splits"

#: 보조 정답으로 쓸 에너지 성분 5개. MM-PBSA 의 물리 성분 + 총점.
#: 평균값만 쓴다(분위·첨도까지 넣으면 같은 정보를 여러 번 맞히게 된다).
AUX_COLUMNS = (
    "en_e_vdw_mean",
    "en_e_elec_mean",
    "en_g_polar_mean",
    "en_g_nonpolar_mean",
    "en_total_score_mean",
)


def cohort(features: pd.DataFrame, pkd_ids: set[str]) -> tuple[list[str], list[str]]:
    """(주 코호트 = pKd ∩ 에너지, 보조 전용 후보 = 에너지만)"""
    has_aux = features.index[features.loc[:, list(AUX_COLUMNS)].notna().any(axis=1)]
    has_aux = set(map(str, has_aux))
    main = sorted(has_aux & pkd_ids)
    aux_only = sorted(has_aux - pkd_ids)
    return main, aux_only


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-nodes", type=int, default=20000)
    ap.add_argument("--accum-steps", type=int, default=1,
                    help="기울기 누적. 유효 배치 = batch-size × accum-steps. "
                         "2026-12-01 진단: 유효 배치 4 → 32 로 과적합 오차 17.6배 감소")
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--lambdas", default="0.03,0.1,0.3,1.0", help="val 로 고를 후보")
    ap.add_argument("--lambda-fixed", type=float, default=0.0, help=">0 이면 탐색을 건너뛴다")
    ap.add_argument("--sweep-seed", type=int, default=0)
    ap.add_argument("--variants", default="off,on,shuffled,no_extra")
    ap.add_argument("--out", default="artifacts/audit/20261130_phase3")
    ap.add_argument("--tag", default="")
    ap.add_argument("--cohort-dir", default="graphs_p3cohort",
                    help="병렬 실행에서는 작업마다 다르게 줘라")
    ap.add_argument("--min-free-vram", type=int, default=4500)
    args = ap.parse_args(argv)

    free, total = free_vram_mib()
    print(f"GPU 빈 VRAM {free}/{total} MiB (요구 {args.min_free_vram})")
    if free >= 0 and free < args.min_free_vram:
        raise SystemExit(f"★ 빈 VRAM {free} MiB — 다른 작업이 GPU 를 쓰고 있다")

    out_dir = ensure_dir(ROOT / args.out)
    features = read_parquet(FEAT / "features.parquet").set_index("system_id")
    split = load_split(SPLITS / "pdbbind_all__cold_protein.json")
    affinity = read_parquet(PROC / "affinity.parquet")
    targets = build_targets(affinity, endpoint="pKd", max_dispersion=1.0, include_censored=False)
    pkd_ids = set(map(str, targets.system_ids))
    main_ids, aux_only_ids = cohort(features, pkd_ids)
    assign = split.assignment()
    aux_only_train = [s for s in aux_only_ids if assign.get(s) == "train"]
    print(f"주 코호트(pKd ∩ 에너지): {len(main_ids):,} · 보조 전용 후보(train fold): "
          f"{len(aux_only_train):,}")
    per_fold = pd.Series([assign.get(s, "?") for s in main_ids]).value_counts()
    print("주 코호트 fold 분포:", per_fold.to_dict())

    # 코호트 그래프 디렉터리 = 주 코호트 + 보조 전용(train)
    keep = {safe_name(s) for s in main_ids} | {safe_name(s) for s in aux_only_train}
    COHORT = FEAT / getattr(args, "cohort_dir", "graphs_p3cohort")
    n_link = link_cohort_graphs(FEAT / "graphs", COHORT, keep)
    print(f"코호트 그래프 링크: {n_link:,}개")
    gdir = COHORT

    def make_cfg(seeds, weight, shuffle, extra) -> GnnTrainConfig:
        return GnnTrainConfig(
            batch_size=args.batch_size, max_nodes_per_batch=args.max_nodes,
            epochs=args.epochs, patience=args.patience, seeds=tuple(seeds),
            accum_steps=args.accum_steps,
            prefer_cuda=True, mixed_precision=True,
            aux_energy_columns=AUX_COLUMNS if weight > 0 else (),
            aux_weight=float(weight),
            aux_shuffle_seed=12345 if shuffle else None,
            include_aux_only_train=bool(extra),
            model=GnnConfig(hidden=128, n_layers=4, dropout=0.1, endpoints=("pKd",), pool="mean"),
        )

    def run(name, seeds, weight, shuffle, extra) -> dict:
        t0 = time.time()
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        print(f"\n=== {name} · λ={weight} · 섞기={shuffle} · 추가={extra} · seeds={seeds} ===",
              flush=True)
        summary = train_static_gnn(
            features, targets, split, graph_dir=gdir, out_dir=out_dir,
            cfg=make_cfg(seeds, weight, shuffle, extra), global_columns=(),
            model_name=name, is_synthetic=False, store=GraphStore(gdir),
        )
        best_val = min(
            (h["val_mae"] for hs in summary["history"].values() for h in hs
             if h["val_mae"] == h["val_mae"]), default=float("nan"))
        row = {
            "model": name, "lambda": float(weight), "shuffled": bool(shuffle),
            "aux_only_included": bool(extra),
            "n_train_total": summary["fold_sizes"]["train"],
            "n_train_with_pkd": summary["n_train_with_pkd"],
            "n_aux_only": summary["n_aux_only_train_systems"],
            "best_val_mae": round(best_val, 4),
            "n_parameters": summary["n_parameters"],
            "seconds": round(time.time() - t0, 1),
            "peak_vram_mib": round(peak_vram_mib(), 1),
        }
        print(json.dumps(row, ensure_ascii=False))
        return row

    tag = f"_{args.tag}" if args.tag else ""
    rows: list[dict] = []

    # ---------------------------------------------------- λ 탐색 (val 만 본다)
    if args.lambda_fixed > 0:
        best_lambda = args.lambda_fixed
        sweep: list[dict] = []
        print(f"\nλ 탐색 생략 — 주어진 값 {best_lambda} 사용")
    else:
        sweep = []
        for lam in [float(x) for x in args.lambdas.split(",")]:
            sweep.append(run(f"p3_sweep_lam{lam}{tag}", [args.sweep_seed], lam, False, True))
        sw = pd.DataFrame(sweep).sort_values("best_val_mae")
        sw.to_csv(out_dir / f"lambda_sweep{tag}.csv", index=False)
        best_lambda = float(sw.iloc[0]["lambda"])
        print(f"\n=== λ 탐색 결과 (val MAE 기준) ===\n{sw.to_string(index=False)}")
        print(f"→ 선택한 λ = {best_lambda} (★ val 로만 골랐다)")

    plan = {
        "off": (f"p3_aux_off{tag}", 0.0, False, False),
        "on": (f"p3_aux_on{tag}", best_lambda, False, True),
        "shuffled": (f"p3_aux_shuffled{tag}", best_lambda, True, True),
        "no_extra": (f"p3_aux_no_extra{tag}", best_lambda, False, False),
    }
    seeds = [int(x) for x in args.seeds.split(",")]
    for key in [k.strip() for k in args.variants.split(",") if k.strip()]:
        name, lam, shuf, extra = plan[key]
        rows.append(run(name, seeds, lam, shuf, extra))

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f"run_table{tag}.csv", index=False)
    write_json({
        "aux_columns": list(AUX_COLUMNS),
        "best_lambda": best_lambda,
        "lambda_candidates": args.lambdas,
        "lambda_chosen_on": "validation only",
        "main_cohort": len(main_ids), "aux_only_train": len(aux_only_train),
        "cohort_folds": {k: int(v) for k, v in per_fold.items()},
        "seeds": seeds, "epochs": args.epochs, "batch_size": args.batch_size,
        "accum_steps": args.accum_steps,
        "effective_batch": args.batch_size * args.accum_steps,
        "patience": args.patience,
        "free_vram_before_mib": free, "sweep": sweep, "runs": rows,
    }, out_dir / f"run_summary{tag}.json")
    print("\n" + table.to_string(index=False))
    print(f"\n저장: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
