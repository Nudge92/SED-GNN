"""진단 후속 — 붕괴의 원인이 **배치 크기**인지 확인한다.

`diagnose_gnn.py` 에서 같은 코드·같은 구조·같은 표본 20개인데 **배치 4 는 못 외우고
배치 20(전체)은 외웠다**(MAE 1.77 vs 0.40). 본 실험(Phase 2·3)은 전부 배치 4 였다.

그래서 세 가지를 가린다:
  1. 문턱이 있는가 — 배치 4·8·16·20 을 쓸어 본다
  2. 표본이 50개여도 같은가 — 20개에서만 생기는 현상인지
  3. **스텝 수 때문인가** — 배치 4 는 epoch 당 5 스텝, 배치 20 은 1 스텝이다.
     배치 4 에 epoch 를 5배 주면 스텝 수가 같아진다. 그래도 못 외우면
     원인은 스텝 수가 아니라 **배치당 기울기의 질**이다.

★ 3번이 중요하다. 이걸 빼면 "오래 돌리면 됐을 것"과 구분되지 않는다.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from diagnose_gnn import overfit_trial, pick_systems  # noqa: E402
from sedgnn.models.gnn import device_for  # noqa: E402
from sedgnn.training.gnn_trainer import GraphStore  # noqa: E402

FEAT = ROOT / "artifacts/features/pdbbind_all_r3"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="artifacts/audit/20261201_diagnose")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    device = device_for(True)
    store = GraphStore(FEAT / "graphs")
    rows, hists = [], []

    for n in (20, 50):
        ids, y = pick_systems(n, args.seed)
        for bs in (4, 8, 16, min(32, n), n):
            if bs > n:
                continue
            res, h = overfit_trial(
                store, ids, y, device, epochs=args.epochs, lr=1e-3, rank_weight=0.0,
                hidden=128, dropout=0.0, batch_size=bs, seed=args.seed,
                label=f"n={n} 배치={bs} epoch={args.epochs}")
            res["n_steps_total"] = args.epochs * ((n + bs - 1) // bs)
            rows.append(res); hists.append(h)
            print(f"  n={n:2d} 배치={bs:2d} 스텝 {res['n_steps_total']:5d} · "
                  f"MAE {res['final_mae']:.4f} · 예측SD/라벨SD "
                  f"{res['final_pred_sd_over_label_sd']:.3f} · "
                  f"{'외움' if res['memorised'] else '못 외움'}", flush=True)

    # ★ 스텝 수 통제: 배치 4 에 epoch 를 5배 준다 (배치 20 과 스텝 수가 같아진다)
    print("\n=== 스텝 수 통제 (배치 4 · epoch 5배) ===", flush=True)
    ids, y = pick_systems(20, args.seed)
    res, h = overfit_trial(store, ids, y, device, epochs=args.epochs * 5, lr=1e-3,
                           rank_weight=0.0, hidden=128, dropout=0.0, batch_size=4,
                           seed=args.seed, label=f"n=20 배치=4 epoch={args.epochs * 5} (스텝통제)")
    res["n_steps_total"] = args.epochs * 5 * 5
    rows.append(res); hists.append(h)
    print(f"  배치=4 epoch={args.epochs*5} 스텝 {res['n_steps_total']} · "
          f"MAE {res['final_mae']:.4f} · {'외움' if res['memorised'] else '못 외움'}", flush=True)

    t = pd.DataFrame(rows)
    t.to_csv(out / "batch_sweep.csv", index=False)
    pd.concat(hists, ignore_index=True).to_csv(out / "batch_sweep_history.csv", index=False)
    summary = {
        "n_trials": len(rows),
        "memorised_configs": t[t.memorised][["label", "final_mae"]].to_dict("records"),
        "step_controlled_batch4_memorised": bool(rows[-1]["memorised"]),
        "step_controlled_batch4_mae": rows[-1]["final_mae"],
    }
    (out / "batch_sweep_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + t[["label", "n_steps_total", "final_mae",
                    "final_pred_sd_over_label_sd", "memorised"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
