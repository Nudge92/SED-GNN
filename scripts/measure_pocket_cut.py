"""포켓 잘라내기의 **비용을 측정**한다 (시연 앱의 가장 큰 한계).

학습은 PDBbind 가 배포한 **포켓 PDB** 로 했다. 사용자가 주는 것은 보통 **단백질
전체** 다. 서빙 코드는 리간드 8 Å 안의 잔기를 남겨 포켓을 근사한다.

그 근사가 예측을 얼마나 움직이는지 **한 복합체로 짐작하지 않고 여러 개로 센다.**
결과는 시연 앱과 DEMO_GUIDE 에 그대로 적는다 — 이 값이 크면 "전체 단백질 입력"은
참고용이고, 믿을 수 있는 입력은 포켓 파일이다.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sedgnn.serving import ComplexInput, predict_complex  # noqa: E402

MODEL = ROOT / "artifacts/models/pdbbind_all_r3/cold_protein/fitted/static_ligand_seed0.joblib"
SYS = ROOT / "data/processed/pdbbind_all/systems.parquet"
PRED = ROOT / "artifacts/models/pdbbind_all_r3/cold_protein/predictions.parquet"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--fold", default="external_test")
    ap.add_argument("--out", default="artifacts/audit/20261201_serving")
    args = ap.parse_args(argv)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    work.mkdir(exist_ok=True)

    sysf = pd.read_parquet(SYS, columns=["system_id", "structure_protein_path",
                                         "structure_pocket_path", "structure_ligand_path"])
    pred = pd.read_parquet(PRED)
    sub = pred[(pred.fold == args.fold) & (pred.model == "static_ligand")
               & (pred.seed == 0) & (pred.cohort == "full")]
    rows = []
    for sid in sorted(sub.system_id):
        if len(rows) >= args.n:
            break
        r = sysf[sysf.system_id == sid]
        if r.empty:
            continue
        r = r.iloc[0]
        pk, lg, pr = (pathlib.Path(r.structure_pocket_path),
                      pathlib.Path(r.structure_ligand_path),
                      pathlib.Path(r.structure_protein_path))
        if not (pk.exists() and lg.exists() and pr.exists()):
            continue
        bench = float(sub[sub.system_id == sid].y_pred.iloc[0])
        y = float(sub[sub.system_id == sid].y_true.iloc[0])
        rec: dict = dict(system_id=sid, y_true=y, benchmark=bench)
        try:
            a = predict_complex(ComplexInput(pk, lg, protein_is_pocket=True, name=sid),
                                MODEL, with_contributions=False, work_dir=work)
            rec["pocket_file"] = a.pKd
            rec["pocket_vs_benchmark"] = abs(a.pKd - bench)
        except Exception as exc:
            rec["pocket_error"] = f"{type(exc).__name__}: {exc}"
        try:
            b = predict_complex(ComplexInput(pr, lg, protein_is_pocket=False, name=sid + "_cut"),
                                MODEL, with_contributions=False, work_dir=work)
            rec["whole_protein_cut"] = b.pKd
            rec["n_pocket_residues_cut"] = b.n_pocket_residues
            rec["n_protein_atoms_cut"] = b.n_protein_atoms
        except Exception as exc:
            rec["cut_error"] = f"{type(exc).__name__}: {exc}"
        if "pocket_file" in rec and "whole_protein_cut" in rec:
            rec["cut_minus_pocket"] = rec["whole_protein_cut"] - rec["pocket_file"]
        rows.append(rec)
        print(f"  {len(rows):2d}/{args.n} {sid:24s} "
              f"벤치 {bench:6.3f} · 포켓파일 {rec.get('pocket_file', float('nan')):6.3f} "
              f"· 전체+잘라내기 {rec.get('whole_protein_cut', float('nan')):6.3f}", flush=True)

    t = pd.DataFrame(rows)
    t.to_csv(out / "pocket_cut_cost.csv", index=False)
    ok = t.dropna(subset=["pocket_file", "whole_protein_cut"]) if len(t) else t
    summary = {
        "n_attempted": int(len(t)),
        "n_both_succeeded": int(len(ok)),
        "pocket_file_vs_benchmark_max_abs_diff":
            float(t["pocket_vs_benchmark"].max()) if "pocket_vs_benchmark" in t else None,
        "cut_minus_pocket_abs_median":
            float(ok["cut_minus_pocket"].abs().median()) if len(ok) else None,
        "cut_minus_pocket_abs_p90":
            float(ok["cut_minus_pocket"].abs().quantile(0.9)) if len(ok) else None,
        "cut_minus_pocket_abs_max":
            float(ok["cut_minus_pocket"].abs().max()) if len(ok) else None,
        "cut_minus_pocket_mean_signed":
            float(ok["cut_minus_pocket"].mean()) if len(ok) else None,
        "mae_pocket_file": float((ok.y_true - ok.pocket_file).abs().mean()) if len(ok) else None,
        "mae_whole_protein_cut":
            float((ok.y_true - ok.whole_protein_cut).abs().mean()) if len(ok) else None,
        "n_pocket_errors": int(t["pocket_error"].notna().sum()) if "pocket_error" in t else 0,
        "n_cut_errors": int(t["cut_error"].notna().sum()) if "cut_error" in t else 0,
    }
    (out / "pocket_cut_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["pocket_file_vs_benchmark_max_abs_diff"] is not None:
        print(f"\n★ 포켓 파일 경로는 벤치마크와 최대차 "
              f"{summary['pocket_file_vs_benchmark_max_abs_diff']:.2e} → 같은 경로다")
    if summary["cut_minus_pocket_abs_median"] is not None:
        print(f"★ 전체 단백질 + 잘라내기는 포켓 파일과 중앙 "
              f"{summary['cut_minus_pocket_abs_median']:.3f} log 차이 "
              f"(p90 {summary['cut_minus_pocket_abs_p90']:.3f} · "
              f"최대 {summary['cut_minus_pocket_abs_max']:.3f})")
        print(f"★ 같은 복합체들의 MAE: 포켓 파일 {summary['mae_pocket_file']:.3f} vs "
              f"전체+잘라내기 {summary['mae_whole_protein_cut']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
