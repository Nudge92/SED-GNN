"""Phase 2 — 데이터 재점검. 저장소에 이미 있는 산출물만 읽어 다시 센다.

출력 artifacts/audit/20261130_data/*.csv
"""
from __future__ import annotations
import json, pathlib
import numpy as np, pandas as pd

OUT = pathlib.Path("artifacts/audit/20261130_data")
D = pathlib.Path("data/processed/pdbbind_all")
S = pathlib.Path("artifacts/splits")
F = pathlib.Path("artifacts/features/pdbbind_all")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    sysd = pd.read_parquet(D / "systems.parquet")
    aff = pd.read_parquet(D / "affinity.parquet")
    exc = pd.read_parquet(D / "exclusions.parquet")
    reg = pd.read_parquet(S / "pdbbind_all_registry.parquet")
    sp = json.load(open(S / "pdbbind_all__cold_protein.json"))
    feat = pd.read_parquet(F / "features.parquet")[["system_id", "has_md", "has_energy", "graph_n_nodes", "graph_n_edges"]]
    fold = {s: f for f in ("train", "val", "test", "external_test", "discarded") for s in sp[f]}

    # 1. 제외 사유
    exc.reason.value_counts().rename("n").to_csv(OUT / "01_exclusions.csv")

    # 2. 엔드포인트 × 관계기호(검열)
    pd.crosstab(aff.endpoint, aff.relation).to_csv(OUT / "02_endpoint_relation.csv")

    # 3. 엔드포인트 × fold (검열 제외)
    a = aff[aff.relation == "="].copy()
    a["pX"] = -np.log10(a.value_molar)
    a["fold"] = a.system_id.map(fold).fillna("없음")
    pd.crosstab(a.endpoint, a.fold).to_csv(OUT / "03_endpoint_fold.csv")

    # 4. pKd fold 별 라벨 분포
    k = a[a.endpoint == "pKd"].merge(feat, on="system_id", how="left") \
         .merge(sysd[["system_id", "pdb_id", "ligand_n_heavy_atoms",
                      "protein_n_residues", "resolution_angstrom", "release_year"]], on="system_id")
    k.groupby("fold").pX.agg(["size", "mean", "std", "min", "max"]).round(3).to_csv(OUT / "04_pkd_label_by_fold.csv")

    # 5. fold 별 보유율·크기·해상도·연도
    k.groupby("fold").agg(
        n=("system_id", "size"), md=("has_md", "sum"), md율=("has_md", "mean"),
        en=("has_energy", "sum"), en율=("has_energy", "mean"),
        중원자_중앙=("ligand_n_heavy_atoms", "median"), 중원자_최대=("ligand_n_heavy_atoms", "max"),
        잔기_중앙=("protein_n_residues", "median"),
        해상도_중앙=("resolution_angstrom", "median"), 연도_중앙=("release_year", "median"),
    ).round(3).to_csv(OUT / "05_fold_coverage.csv")

    # 6. ★ 군집 크기로 본 폐기의 정체
    gsz = reg.protein_group.value_counts(); lsz = reg.ligand_group.value_counts()
    r = reg.copy()
    r["단백질군집크기"] = r.protein_group.map(gsz)
    r["리간드군집크기"] = r.ligand_group.map(lsz)
    r["fold"] = r.system_id.map(fold).fillna("없음")
    md = set(feat[feat.has_md.astype(bool)].system_id)
    r["MD보유"] = r.system_id.isin(md)
    r.groupby("fold")[["단백질군집크기", "리간드군집크기"]].agg(["size", "median", "mean"]).round(1) \
     .to_csv(OUT / "06_group_size_by_fold.csv")
    r.groupby("MD보유")[["단백질군집크기", "리간드군집크기"]].agg(["size", "median", "mean"]).round(1) \
     .to_csv(OUT / "07_group_size_by_md.csv")

    # 8. ★ MD 코호트가 무작위 부분집합인가 (pool+external 안에서만 비교)
    kk = k[k.fold != "discarded"]
    kk.groupby("has_md").agg(
        n=("system_id", "size"), pKd평균=("pX", "mean"), pKd표준편차=("pX", "std"),
        중원자_중앙=("ligand_n_heavy_atoms", "median"), 잔기_중앙=("protein_n_residues", "median"),
        해상도_중앙=("resolution_angstrom", "median"), 연도_중앙=("release_year", "median"),
        에너지보유율=("has_energy", "mean"),
    ).round(3).to_csv(OUT / "08_md_cohort_vs_rest.csv")

    # 9. 폐기가 MD 를 하나도 안 지운 이유 — 비external MD 가 external 군집과 겹치나
    ext = set(sp["external_test"]); disc = set(sp["discarded"])
    idx = reg.set_index("system_id")
    epg = {idx.protein_group[s] for s in ext}; elg = {idx.ligand_group[s] for s in ext}
    nonext_md = md - ext
    overlap = sum(1 for s in nonext_md
                  if idx.protein_group[s] in epg or idx.ligand_group[s] in elg)
    base = [s for s in idx.index if s not in ext]
    base_rate = sum(1 for s in base
                    if idx.protein_group[s] in epg or idx.ligand_group[s] in elg) / len(base)
    pd.DataFrame([dict(항목="비external MD 시스템", 값=len(nonext_md)),
                  dict(항목="그중 external 군집과 겹침(=폐기 대상)", 값=overlap),
                  dict(항목="폐기된 MD 시스템", 값=len(md & disc)),
                  dict(항목="전체 비external 시스템 폐기율", 값=round(base_rate, 4)),
                  dict(항목="external 285 중 MD 보유", 값=len(md & ext))]) \
      .to_csv(OUT / "09_why_no_md_discarded.csv", index=False)

    # 10. 그래프 크기
    feat.describe().round(1).to_csv(OUT / "10_graph_size.csv")

    # 11. ★ 궤적 등록 결산 — join_audit 의 거부 행을 그대로 세면 틀린다
    ids = {str(i).lower() for i in json.loads((pathlib.Path("data/raw/v2_download_list.json")).read_text())}
    cand = sysd.assign(pdb=sysd.pdb_id.str.lower()).query("pdb in @ids")
    tr = pd.read_parquet(D / "trajectories.parquet")
    reg_ids = set(tr.system_id)
    unreg = set(cand.system_id) - reg_ids
    ja = pd.read_parquet(D / "join_audit.parquet")
    jt = ja[ja.relation == "trajectory"].copy()
    jt["새문구"] = jt.reason.astype(str).str.contains("리간드가 다른 분자|결합해 있지 않음")
    jt["옛문구"] = jt.reason.astype(str).str.contains("구성 불일치")
    jt["경로오류"] = ~(jt.새문구 | jt.옛문구)
    per = jt.groupby("system_id")[["새문구", "옛문구", "경로오류"]].any()
    pd.DataFrame([
        dict(항목="다운로드 목록 pdb_id", 값=len(ids)),
        dict(항목="그 pdb 를 가진 시스템", 값=len(cand)),
        dict(항목="등록된 궤적", 값=len(tr)),
        dict(항목="미등록", 값=len(unreg)),
        dict(항목="  └ 구성 검증 실패", 값=int(per.loc[list(unreg)].새문구.sum())),
        dict(항목="  └ 파일/토폴로지 오류", 값=int(per.loc[list(unreg)].경로오류.sum())),
        dict(항목="join_audit 거부 행", 값=int(len(jt))),
        dict(항목="join_audit 고유 시스템", 값=int(jt.system_id.nunique())),
        dict(항목="★ 거부 기록이 있으나 최종 등록됨", 값=int(len(per) - len(unreg))),
        dict(항목="축소 단위 경고", 값=int(tr.frame_selection.str.contains("reduced unit").sum())),
    ]).to_csv(OUT / "11_trajectory_accounting.csv", index=False)
    print(f"저장 {OUT}")
    for p in sorted(OUT.glob("*.csv")):
        print(" ", p.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
