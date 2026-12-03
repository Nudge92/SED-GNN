"""진단 후속 2 — "더 오래 돌리면 됐을 것"을 배제한다.

배치 스윕 결과: n=50 에서 배치 4(3,900 스텝) MAE 1.475 vs 배치 32(600 스텝) **0.351**.
스텝을 6.5배 **줄이고** 오차를 4.2배 **줄였다**. 그래도 반론이 가능하다 —
"배치 4 에 스텝을 더 주면 따라잡았을 것". 그걸 직접 시험한다.

배치 4 에 epoch 를 5배·37배 줘서 스텝 수를 배치 32 보다 **많게** 만든다.
그래도 못 외우면 원인은 스텝 수가 아니라 **배치당 기울기의 질**이다.
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from diagnose_gnn import overfit_trial, pick_systems  # noqa: E402
from sedgnn.models.gnn import device_for  # noqa: E402
from sedgnn.training.gnn_trainer import GraphStore  # noqa: E402


def main() -> int:
    out = ROOT / "artifacts/audit/20261201_diagnose"
    out.mkdir(parents=True, exist_ok=True)
    store = GraphStore(ROOT / "artifacts/features/pdbbind_all_r3/graphs")
    dev = device_for(True)
    rows, hists = [], []
    plan = [
        (20, 4, 1500),    # 스텝 7,500  (배치 20 의 300 스텝보다 25배)
        (50, 4, 1875),    # 스텝 23,437 (배치 32 의 600 스텝보다 39배)
        (50, 32, 300),    # 기준 (스윕에서 외웠던 설정 · 재현 확인)
    ]
    for n, bs, ep in plan:
        ids, y = pick_systems(n, 0)
        res, h = overfit_trial(store, ids, y, dev, epochs=ep, lr=1e-3, rank_weight=0.0,
                               hidden=128, dropout=0.0, batch_size=bs, seed=0,
                               label=f"n={n} 배치={bs} epoch={ep}")
        res["n_steps_total"] = ep * ((n + bs - 1) // bs)
        rows.append(res)
        hists.append(h)
        verdict = "외움" if res["memorised"] else "못 외움"
        print(f"n={n} 배치={bs} 스텝 {res['n_steps_total']:6d} · MAE {res['final_mae']:.4f} "
              f"· 예측SD/라벨SD {res['final_pred_sd_over_label_sd']:.3f} · {verdict}",
              flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "step_control.csv", index=False)
    pd.concat(hists, ignore_index=True).to_csv(out / "step_control_history.csv", index=False)
    print()
    print(t[["label", "n_steps_total", "final_mae", "final_pred_sd_over_label_sd",
             "memorised"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
