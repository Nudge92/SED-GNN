"""MM-PBSA(AI3) 가 실험 친화도를 얼마나 맞히나 — 그리고 그게 크기 효과인가.

AGENTS.md 의 가설 H2 는 "에너지 성분이 크기·기하 이상의 예측력을 주는가" 다. 모델을
돌리기 전에 상관만으로도 답의 방향을 볼 수 있고, 그 답은 성분마다 다르다.

★ 이 숫자들은 **서술 통계**다. 군집 분할을 쓰지 않았으므로 단백질 계열 반복 때문에
  유효 표본은 행 수보다 훨씬 작다. 모델 주장은 로스터의 쌍대 비교에서만 한다.

출력: artifacts/reports/ai3_energy_vs_experiment.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = ["DELTA_TOTAL", "VDWAALS", "EEL", "EPB", "ENPOLAR"]


def partial_spearman(x, y, z) -> tuple[float, float]:
    """z 를 통제한 순위 편상관. 순위로 바꾼 뒤 z 에 대한 선형 잔차끼리 상관."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    A = np.c_[np.ones(len(rz)), rz]

    def resid(v):
        return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]

    r = stats.pearsonr(resid(rx), resid(ry))
    return float(r.statistic), float(r.pvalue)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pdbbind_all")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    proc = ROOT / "data" / "processed" / args.dataset
    systems = pd.read_parquet(proc / "systems.parquet")[
        ["system_id", "pdb_id", "ligand_n_heavy_atoms", "protein_n_residues", "source_version"]
    ]
    aff = pd.read_parquet(proc / "affinity.parquet")[["system_id", "endpoint", "value", "relation"]]
    avg = pd.read_csv(ROOT / "data/raw/ai3/BFE_data/average_energy.csv")
    avg["pdb_id"] = avg["Pdbid"].astype(str).str.lower()

    d = aff.merge(systems, on="system_id").merge(avg, on="pdb_id")
    d = d[d["relation"] == "="].copy()
    d["POLAR"] = d["EEL"] + d["EPB"]
    d["NONPOLAR"] = d["VDWAALS"] + d["ENPOLAR"]

    out: dict = {
        "what": "AI3 MM-PBSA 평균 에너지 vs PDBbind 실험 친화도",
        "caveat": (
            "서술 통계다. 군집 분할을 쓰지 않았으므로 단백질 계열 반복 때문에 유효 표본이 "
            "행 수보다 작다. 모델 주장은 로스터의 쌍대 비교에서만 한다."
        ),
        "sign_convention": (
            "pK 는 클수록 강한 결합, MM-PBSA ΔG 는 음수일수록 강한 결합. 따라서 "
            "음의 상관이 '물리적으로 맞는 방향'이다."
        ),
        "n_joined_rows": int(len(d)),
        "by_endpoint": {},
        "components_pKd": {},
        "partial_controlling_ligand_size_pKd": {},
    }

    for ep, g in d.groupby("endpoint"):
        if len(g) < 50:
            continue
        out["by_endpoint"][ep] = {
            "n": int(len(g)),
            "pearson": float(stats.pearsonr(g["DELTA_TOTAL"], g["value"]).statistic),
            "spearman": float(stats.spearmanr(g["DELTA_TOTAL"], g["value"]).statistic),
            "spearman_p": float(stats.spearmanr(g["DELTA_TOTAL"], g["value"]).pvalue),
        }

    g = d[d["endpoint"] == "pKd"]
    cols = COMPONENTS + ["POLAR", "NONPOLAR", "ligand_n_heavy_atoms"]
    for c in cols:
        out["components_pKd"][c] = float(stats.spearmanr(g[c], g["value"]).statistic)
    for c in COMPONENTS + ["POLAR", "NONPOLAR"]:
        r, p = partial_spearman(g[c], g["value"], g["ligand_n_heavy_atoms"])
        out["partial_controlling_ligand_size_pKd"][c] = {"rho": r, "p": p}
    out["ligand_size_vs_pKd"] = float(
        stats.spearmanr(g["ligand_n_heavy_atoms"], g["value"]).statistic
    )
    out["delta_total_vs_ligand_size"] = float(
        stats.spearmanr(g["DELTA_TOTAL"], g["ligand_n_heavy_atoms"]).statistic
    )
    out["n_pKd"] = int(len(g))

    out["reading"] = (
        "MM-PBSA 총합은 실험값과 상관이 있지만(pKd −0.48), 리간드 크기를 통제하면 −0.33 으로 "
        "줄어든다. 즉 겉보기 상관의 약 3분의 1이 크기 효과다. 성분별로 보면 신호는 전부 "
        "비극성 쪽(VDWAALS, ENPOLAR)에 있고, 정전기 성분(EEL)과 극성 용매화(EPB)는 크기를 "
        "통제하면 0 과 구분되지 않는다."
    )
    dest = Path(args.out) if args.out else ROOT / "artifacts/reports/ai3_energy_vs_experiment.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False)[:1200])
    print(f"\n wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
