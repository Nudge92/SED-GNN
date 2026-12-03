"""GNN 이 서로 다른 복합체에 거의 같은 값을 내놓은 원인을 가른다.

왜 이 진단이 필요한가
---------------------
Phase 2·3 에서 GNN 변종 8개 중 7개가 **상수에 가까운 예측**을 냈다
(test 예측 표준편차가 라벨 표준편차의 0.0~4.3%). 가능한 원인이 네 가지인데
성능 숫자만으로는 구분되지 않는다:

  (가) 데이터 부족 — 587~692개로는 일반화가 안 된다
  (나) 모델 구조 — 이 아키텍처가 신호를 못 담는다
  (다) 학습 설정 — lr·손실 가중치·배치 때문에 평균으로 수렴한다
  (라) **코드 오류** — 입력이 안 들어가거나 기울기가 안 흐른다

### 가르는 방법: "20개를 외울 수 있는가"

소수의 표본을 **과적합**시키는 것은 신경망 디버깅의 표준 1단계다.
검증셋 없이 같은 20개를 수백 번 보여 주면, 정상적인 모델은 **그 20개를 외운다**
(train MAE → 0). 외우지 못하면 (라) 또는 (나)·(다)이고, 외운다면 **코드는
정상이며 문제는 일반화**다 — 즉 (가).

이 구분이 중요한 이유: (가)이면 "데이터를 더 모아라"가 결론이고,
(라)이면 지금까지의 모든 결론을 **다시 재야** 한다.

### 진단 항목

1. **입력 도달** — 서로 다른 복합체가 모델에 실제로 다른 입력으로 들어가는가
   (노드 특징의 시스템 간 분산 · 임베딩이 복합체마다 다른가)
2. **기울기 흐름** — 층마다 기울기가 0 이 아니고 파라미터가 갱신되는가
3. ★ **과적합 시험** — 20·50개를 검증 없이 외우게 한다
4. **예측 분포 추적** — epoch 마다 예측 표준편차를 기록(붕괴 시점을 본다)
5. **설정 분리** — 순위 손실·학습률을 바꿔 (다)를 배제하거나 확정

결과는 `artifacts/audit/20261201_diagnose/` 에 쓴다. 원인을 확정하지 못하면
**미확정으로 적는다**(지어내지 않는다).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sedgnn.common.io import read_parquet  # noqa: E402
from sedgnn.data.splits import load_split  # noqa: E402
from sedgnn.data.targets import build_targets  # noqa: E402
from sedgnn.models.gnn import GnnConfig, StaticGNN, autocast_context, device_for  # noqa: E402
from sedgnn.training.gnn_trainer import GraphStore, _collate  # noqa: E402
from sedgnn.training.losses import masked_huber, within_target_ranking_loss  # noqa: E402

FEAT = ROOT / "artifacts/features/pdbbind_all_r3"
PROC = ROOT / "data/processed/pdbbind_all"
SPLITS = ROOT / "artifacts/splits"


def pick_systems(n: int, seed: int = 0) -> tuple[list[str], pd.Series]:
    """MD 코호트의 train fold 에서 n 개. pKd 가 **넓게 퍼지도록** 고른다.

    무작위로 뽑으면 라벨이 좁은 구간에 몰릴 수 있고, 그러면 "상수를 예측해도
    MAE 가 작다" — 과적합 시험의 민감도가 떨어진다. 분위로 고르게 뽑는다.
    """
    store = GraphStore(FEAT / "graphs")
    split = load_split(SPLITS / "pdbbind_all__cold_protein.json")
    targets = build_targets(read_parquet(PROC / "affinity.parquet"), endpoint="pKd",
                            max_dispersion=1.0, include_censored=False)
    assign = split.assignment()
    ids = [s for s in map(str, targets.system_ids) if assign.get(s) == "train"]
    ids = store.available(sorted(ids))
    y = targets.frame.loc[ids, "value"].astype(float)
    order = y.sort_values().index.to_list()
    idx = np.linspace(0, len(order) - 1, n).round().astype(int)
    chosen = [order[i] for i in dict.fromkeys(idx)]
    return chosen, targets.frame.loc[chosen, "value"].astype(float)


def check_inputs(store: GraphStore, ids: list[str]) -> dict:
    """진단 1 — 서로 다른 복합체가 다른 입력으로 들어가는가."""
    graphs = [store.get(s) for s in ids]
    n_nodes = [int(g["node_features"].shape[0]) for g in graphs]
    n_edges = [int(g["edge_index"].shape[1]) for g in graphs]
    # 시스템별 노드 특징 평균 → 그 평균들이 시스템끼리 다른가
    means = np.stack([np.asarray(g["node_features"], dtype=float).mean(axis=0) for g in graphs])
    col_sd = means.std(axis=0)
    finite = np.isfinite(means).all()
    return {
        "n_systems": len(ids),
        "n_nodes_min_max": [min(n_nodes), max(n_nodes)],
        "n_edges_min_max": [min(n_edges), max(n_edges)],
        "node_feature_cols": int(means.shape[1]),
        "cols_with_between_system_variance": int((col_sd > 1e-9).sum()),
        "between_system_sd_median": float(np.median(col_sd)),
        "all_finite": bool(finite),
    }


def check_embeddings(model: StaticGNN, store: GraphStore, ids: list[str],
                     device: torch.device) -> dict:
    """진단 1-b — 학습 **전** 모델이 복합체마다 다른 임베딩을 내는가."""
    model.eval()
    with torch.no_grad():
        batch = _collate(store, ids, None).to(device)
        z = model.embedding(batch).float().cpu().numpy()
        pred = model(batch)["pKd"].float().cpu().numpy()
    return {
        "embedding_dim": int(z.shape[1]),
        "embedding_between_system_sd_median": float(np.median(z.std(axis=0))),
        "embedding_pairwise_cosine_min": float(
            (z @ z.T / (np.linalg.norm(z, axis=1)[:, None] * np.linalg.norm(z, axis=1)[None, :]
                        + 1e-12)).min()
        ),
        "untrained_pred_sd": float(pred.std()),
        "untrained_pred_unique": int(len(np.unique(np.round(pred, 6)))),
    }


def check_gradients(model: StaticGNN, store: GraphStore, ids: list[str], y: pd.Series,
                    device: torch.device, rank_weight: float) -> dict:
    """진단 2 — 기울기가 흐르고 파라미터가 갱신되는가 (1 step)."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    batch = _collate(store, ids, None).to(device)
    yt = torch.tensor(y.loc[ids].to_numpy(float), dtype=torch.float32, device=device)
    mask = torch.ones_like(yt)
    opt.zero_grad(set_to_none=True)
    out = model(batch)
    loss = masked_huber(out["pKd"], yt, mask, delta=1.0)
    if rank_weight > 0:
        loss = loss + rank_weight * within_target_ranking_loss(
            out["pKd"], yt, mask, ["ALL"] * len(ids), ["pKd"] * len(ids))
    loss.backward()
    grads = {n: float(p.grad.detach().norm()) for n, p in model.named_parameters()
             if p.grad is not None}
    zero = [n for n, g in grads.items() if g == 0.0]
    opt.step()
    moved = sum(
        1 for k, v in model.state_dict().items()
        if v.dtype.is_floating_point and not torch.equal(v, before[k])
    )
    n_float = sum(1 for v in model.state_dict().values() if v.dtype.is_floating_point)
    return {
        "loss_first_step": float(loss.detach()),
        "n_params_with_grad": len(grads),
        "grad_norm_min": min(grads.values()) if grads else None,
        "grad_norm_median": float(np.median(list(grads.values()))) if grads else None,
        "grad_norm_max": max(grads.values()) if grads else None,
        "n_zero_grad_tensors": len(zero),
        "zero_grad_names": zero[:8],
        "n_float_tensors_moved_after_one_step": moved,
        "n_float_tensors": n_float,
    }


def overfit_trial(store: GraphStore, ids: list[str], y: pd.Series, device: torch.device,
                  *, epochs: int, lr: float, rank_weight: float, hidden: int,
                  dropout: float, batch_size: int, seed: int = 0,
                  pool: str = "mean", label: str = "") -> tuple[dict, pd.DataFrame]:
    """진단 3·4 — 검증 없이 같은 표본을 반복 학습. 외워지면 코드는 정상이다."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    probe = store.get(ids[0])
    cfg = GnnConfig(hidden=hidden, n_layers=4, dropout=dropout, endpoints=("pKd",), pool=pool)
    model = StaticGNN(probe["node_features"].shape[1], probe["edge_features"].shape[1],
                      cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    yt_all = y.loc[ids].to_numpy(float)
    hist = []
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(ids))
        tot, nb = 0.0, 0
        for s in range(0, len(order), batch_size):
            chunk = [ids[i] for i in order[s:s + batch_size]]
            batch = _collate(store, chunk, None).to(device)
            yt = torch.tensor(y.loc[chunk].to_numpy(float), dtype=torch.float32, device=device)
            mask = torch.ones_like(yt)
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            loss = masked_huber(out["pKd"], yt, mask, delta=1.0)
            if rank_weight > 0:
                loss = loss + rank_weight * within_target_ranking_loss(
                    out["pKd"], yt, mask, ["ALL"] * len(chunk), ["pKd"] * len(chunk))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()); nb += 1
        model.eval()
        with torch.no_grad():
            b = _collate(store, ids, None).to(device)
            p = model(b)["pKd"].float().cpu().numpy()
        hist.append({
            "epoch": ep, "train_loss": tot / max(1, nb),
            "mae": float(np.abs(p - yt_all).mean()),
            "pred_sd": float(p.std()), "pred_sd_over_label_sd": float(p.std() / yt_all.std()),
            "pred_min": float(p.min()), "pred_max": float(p.max()),
        })
    h = pd.DataFrame(hist)
    h["trial"] = label
    best = h.loc[h.mae.idxmin()]
    return {
        "label": label, "n_systems": len(ids), "epochs": epochs, "lr": lr,
        "rank_weight": rank_weight, "hidden": hidden, "dropout": dropout,
        "batch_size": batch_size, "pool": pool,
        "label_sd": float(yt_all.std()), "label_min": float(yt_all.min()),
        "label_max": float(yt_all.max()),
        "final_mae": float(h.mae.iloc[-1]), "best_mae": float(best.mae),
        "final_pred_sd": float(h.pred_sd.iloc[-1]),
        "final_pred_sd_over_label_sd": float(h.pred_sd_over_label_sd.iloc[-1]),
        "memorised": bool(h.mae.iloc[-1] < 0.2 * yt_all.std()),
        "seconds": round(time.time() - t0, 1),
    }, h


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="artifacts/audit/20261201_diagnose")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--sizes", default="20,50")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    device = device_for(True)
    store = GraphStore(FEAT / "graphs")
    sizes = [int(x) for x in args.sizes.split(",")]
    report: dict = {"device": str(device), "sizes": sizes, "epochs": args.epochs}

    ids20, y20 = pick_systems(sizes[0], args.seed)
    print(f"장치 {device} · 진단 표본 {len(ids20)}개 (pKd {y20.min():.2f}~{y20.max():.2f})")

    print("\n=== 진단 1: 입력이 복합체마다 다른가 ===")
    report["inputs"] = check_inputs(store, ids20)
    print(json.dumps(report["inputs"], ensure_ascii=False, indent=2))

    probe = store.get(ids20[0])
    cfg = GnnConfig(hidden=128, n_layers=4, dropout=0.1, endpoints=("pKd",), pool="mean")
    torch.manual_seed(args.seed)
    model = StaticGNN(probe["node_features"].shape[1], probe["edge_features"].shape[1],
                      cfg).to(device)
    print("\n=== 진단 1-b: 학습 전 임베딩이 복합체마다 다른가 (풀링별) ===")
    report["embeddings_untrained"] = {}
    for pool in ("mean", "sum"):
        torch.manual_seed(args.seed)
        m = StaticGNN(probe["node_features"].shape[1], probe["edge_features"].shape[1],
                      GnnConfig(hidden=128, n_layers=4, dropout=0.1, endpoints=("pKd",),
                                pool=pool)).to(device)
        report["embeddings_untrained"][pool] = check_embeddings(m, store, ids20, device)
        print(f"  [{pool}] " + json.dumps(report["embeddings_untrained"][pool],
                                          ensure_ascii=False))

    print("\n=== 진단 2: 기울기가 흐르고 파라미터가 갱신되는가 ===")
    report["gradients"] = check_gradients(model, store, ids20, y20, device, rank_weight=0.1)
    print(json.dumps(report["gradients"], ensure_ascii=False, indent=2))

    print(f"\n=== 진단 3·4: 과적합 시험 ({args.epochs} epoch · 검증 없음) ===")
    trials, hists = [], []
    grid = [
        dict(label="기본설정(rank 0.1 · lr 1e-3 · dropout 0.1)", lr=1e-3, rank_weight=0.1,
             hidden=128, dropout=0.1, batch_size=4),
        dict(label="순위손실 끔(rank 0)", lr=1e-3, rank_weight=0.0,
             hidden=128, dropout=0.1, batch_size=4),
        dict(label="dropout 0 · 순위손실 끔", lr=1e-3, rank_weight=0.0,
             hidden=128, dropout=0.0, batch_size=4),
        dict(label="lr 1e-2 · dropout 0 · 순위손실 끔", lr=1e-2, rank_weight=0.0,
             hidden=128, dropout=0.0, batch_size=4),
        dict(label="배치 전체(20) · dropout 0 · 순위손실 끔", lr=1e-3, rank_weight=0.0,
             hidden=128, dropout=0.0, batch_size=len(ids20)),
        # ★ 풀링 가설: 평균 풀링이 복합체 차이를 지운다면 **합 풀링**은 달라야 한다
        #   (합은 노드 수와 총량 정보를 남긴다). 구조 원인 (나) 를 직접 시험한다.
        dict(label="★합 풀링(sum) · dropout 0 · 순위손실 끔", lr=1e-3, rank_weight=0.0,
             hidden=128, dropout=0.0, batch_size=4, pool="sum"),
        dict(label="★합 풀링 + lr 1e-2", lr=1e-2, rank_weight=0.0,
             hidden=128, dropout=0.0, batch_size=4, pool="sum"),
    ]
    for g in grid:
        label = g.pop("label")
        res, h = overfit_trial(store, ids20, y20, device, epochs=args.epochs,
                               seed=args.seed, label=label, **g)
        trials.append(res); hists.append(h)
        print(f"  {label:44s} final MAE {res['final_mae']:.4f} "
              f"(라벨 표준편차 {res['label_sd']:.3f}) · 예측SD/라벨SD "
              f"{res['final_pred_sd_over_label_sd']:.3f} · "
              f"{'외움' if res['memorised'] else '못 외움'} · {res['seconds']:.0f}초")

    if len(sizes) > 1:
        print(f"\n=== 진단 3-b: 표본 {sizes[1]}개로 같은 시험 ===")
        ids50, y50 = pick_systems(sizes[1], args.seed)
        res, h = overfit_trial(store, ids50, y50, device, epochs=args.epochs, lr=1e-3,
                               rank_weight=0.0, hidden=128, dropout=0.0, batch_size=4,
                               seed=args.seed, label=f"{sizes[1]}개 · dropout 0 · 순위손실 끔")
        trials.append(res); hists.append(h)
        print(f"  final MAE {res['final_mae']:.4f} (라벨 표준편차 {res['label_sd']:.3f}) · "
              f"{'외움' if res['memorised'] else '못 외움'}")

    t = pd.DataFrame(trials)
    t.to_csv(out / "overfit_trials.csv", index=False)
    pd.concat(hists, ignore_index=True).to_csv(out / "overfit_history.csv", index=False)
    report["trials"] = trials
    report["any_memorised"] = bool(t.memorised.any())
    (out / "diagnose_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n★ 표본을 외운 설정이 하나라도 있는가: {report['any_memorised']}")
    print(f"저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
