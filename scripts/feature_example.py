"""복합체 **하나**의 Feature 추출 예시를 실제 산출물에서 만든다 (포트폴리오 항목).

왜 하나를 끝까지 보여 주나: 456열이라는 숫자는 아무것도 설명하지 않는다. 한 복합체가
어떤 값을 갖고, 그 값이 어디서 왔고, 비어 있으면 왜 비었는지를 보여야 "Feature 를
만들었다"는 말이 검증 가능해진다.

고르는 기준: **external 평가셋**(학습에 쓰지 않은 것) 중 **MD·에너지를 모두 보유**한
복합체. 그래야 여섯 블록이 전부 채워진 예시가 된다.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "PORTFOLIO_ASSETS"
FEAT = ROOT / "artifacts/features/pdbbind_all_r3"

BLOCK = {"st_": "정적 계면 기하", "lig_": "리간드 성질", "prot_": "단백질 조성",
         "md_": "MD 요약", "en_": "계산 에너지", "fus_": "융합(교차)"}


def block_of(col: str) -> str:
    for k, v in BLOCK.items():
        if col.startswith(k):
            return v
    return "메타·플래그"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    feat = pd.read_parquet(FEAT / "features.parquet").set_index("system_id")
    pred = pd.read_parquet(
        ROOT / "artifacts/models/pdbbind_all_r3/cold_protein/predictions.parquet")
    ext = pred[(pred.fold == "external_test") & (pred.model == "static_ligand")]
    cand = [s for s in ext.system_id.unique()
            if s in feat.index and bool(feat.loc[s, "has_md"]) and bool(feat.loc[s, "has_energy"])]
    if not cand:
        raise SystemExit("MD·에너지를 모두 가진 external 복합체가 없다")
    sid = sorted(cand)[0]
    row = feat.loc[sid]

    blocks = pd.Series([block_of(c) for c in feat.columns], index=feat.columns)
    summary = []
    for name in list(BLOCK.values()) + ["메타·플래그"]:
        cols = blocks[blocks == name].index
        v = pd.to_numeric(row[cols], errors="coerce")
        summary.append(dict(블록=name, 열수=len(cols), 값있음=int(v.notna().sum()),
                            결측=int(v.isna().sum()),
                            결측률=round(float(v.isna().mean()) * 100, 1)))
    s = pd.DataFrame(summary)

    # 블록마다 사람이 읽을 수 있는 대표 열 몇 개
    picks = {
        "정적 계면 기하": ["st_n_contacts_4.0", "st_min_interface_distance",
                      "st_buried_sasa", "st_n_hbonds"],
        "리간드 성질": ["lig_n_heavy_atoms", "lig_mol_weight", "lig_logp",
                   "lig_n_rotatable_bonds"],
        "단백질 조성": ["prot_n_residues", "prot_frac_hydrophobic"],
        "MD 요약": ["md_n_replicas", "md_ligand_pose_rmsd_mean",
                  "md_n_contacts_4.5_mean", "md_n_hbonds_mean"],
        "계산 에너지": ["en_e_vdw_mean", "en_e_elec_mean", "en_g_polar_mean",
                   "en_total_score_mean"],
        "융합(교차)": [c for c in feat.columns if c.startswith("fus_")][:3],
    }
    rows = []
    for blk, cols in picks.items():
        for c in cols:
            if c in feat.columns:
                val = row[c]
                rows.append(dict(블록=blk, 열=c,
                                 값=(None if pd.isna(val) else float(val)
                                    if np.isscalar(val) and not isinstance(val, (str, bool))
                                    else val)))
    ex = pd.DataFrame(rows)

    y = float(ext[ext.system_id == sid].y_true.iloc[0])
    p = float(ext[ext.system_id == sid].groupby("system_id").y_pred.mean().iloc[0])
    meta = {
        "system_id": sid,
        "fold": "external_test (학습에 쓰지 않음)",
        "실험 pKd": round(y, 4),
        "예측 pKd (static_ligand · 시드 3개 평균)": round(p, 4),
        "절대 오차": round(abs(y - p), 4),
        "전체 Feature 열": int(feat.shape[1]),
        "이 복합체에서 값이 있는 열": int(pd.to_numeric(row, errors="coerce").notna().sum()),
        "has_md": bool(row["has_md"]),
        "has_energy": bool(row["has_energy"]),
        "md_n_replicas": (None if pd.isna(row.get("md_n_replicas"))
                          else float(row["md_n_replicas"])),
    }
    s.to_csv(OUT / "tables" / "feature_example_blocks.csv", index=False)
    ex.to_csv(OUT / "tables" / "feature_example_values.csv", index=False)
    (OUT / "tables" / "feature_example_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print()
    print(s.to_string(index=False))
    print()
    print(ex.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
