"""Export the public results tables: English headers, aggregates only.

Reads the private working copy's result tables and writes the subset that may be
redistributed into ``results/tables/`` of the public release.

The rule applied here
---------------------
Aggregates (counts, means, MAE, RMSE, confidence intervals, correlations,
percentiles, per-bin summaries) are published. **Individual experimental
binding-affinity values are not** -- not even with the identifier removed or
hashed, because the value itself is the restricted datum and row order
re-attaches it. Two source tables are therefore not copied but reduced:

* observed-vs-predicted (4,070 rows of ``y_true``) -> per-fold error summary
  plus an absolute-error histogram (bin edges and counts).
* similarity-vs-error (107 rows of ``y``) -> per identity bin: n and mean /
  median absolute error.

Run from the public release root:
    python tools/export_results_tables.py --source /path/to/private/repo
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd

OUT_SUBDIR = "results/tables"


def _w(df: pd.DataFrame, out: pathlib.Path, name: str) -> None:
    df.to_csv(out / name, index=False)
    print(f"  {name:38s} {len(df):5d} rows")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default=".")
    a = ap.parse_args(argv)
    src = pathlib.Path(a.source).resolve()
    tab = src / "PORTFOLIO_ASSETS/tables"
    aud = src / "artifacts/audit"
    out = pathlib.Path(a.out).resolve() / OUT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    print(f"source: {src}\nout:    {out}")

    # ---------------------------------------------------------- 1 data inventory
    d = pd.read_csv(tab / "01_데이터_확보량.csv")
    d.columns = ["item", "count", "note"]
    d["item"] = ["PDBbind v2020 index records", "Systems after curation",
                 "pKd labels", "MD trajectory files", "Complexes with MD",
                 "Complexes with computed energy", "Frame graphs"]
    d["note"] = ["PDBbind v2020 general index", "1,135 excluded",
                 "not pooled with pKi / pIC50", "AI3/PLAS V2, 3 replicas",
                 "systems a trajectory was attached to", "AI3 MM-PBSA",
                 "2,580 complexes x 6 frames"]
    _w(d, out, "01_data_inventory.csv")

    # ---------------------------------------------------------- 2 curation
    d = pd.read_csv(tab / "02_정제_전후.csv")
    d.columns = ["stage", "count", "kind", "exclusion_reason"]
    d["kind"] = d["kind"].map({"단계": "stage", "사유": "reason"})
    d["stage"] = d["stage"].map({"색인 레코드": "index records",
                                 "정제 후 systems": "systems after curation"})
    _w(d, out, "02_curation.csv")

    # ---------------------------------------------------------- 3 fold summary
    # Mean and standard deviation of the label per fold are aggregates; the
    # per-fold minimum and maximum are single measured values, so they are not
    # carried over.
    d = pd.read_csv(tab / "03_pKd_분포.csv")
    d = d[["fold", "size", "mean", "std"]].rename(
        columns={"size": "n_systems", "mean": "label_mean", "std": "label_sd"})
    _w(d, out, "03_fold_summary.csv")

    # ---------------------------------------------------------- 4 feature blocks
    d = pd.read_csv(tab / "04_Feature_그룹.csv")
    d.columns = ["block", "n_columns"]
    d["block"] = d["block"].map({
        "MD 요약": "MD summary (md_)", "계산 에너지": "computed energy (en_)",
        "단백질 조성": "protein composition (prot_)",
        "정적 계면 기하": "static interface geometry (st_)",
        "융합(교차)": "fusion / cross-block (fus_)",
        "기타·메타": "meta and availability flags",
        "리간드 성질": "ligand descriptors (lig_)"})
    _w(d, out, "04_feature_blocks.csv")

    # ---------------------------------------------------------- 5 model scores
    d = pd.read_csv(tab / "05_모델별_MAE_RMSE.csv")
    #: which run is the one quoted in the README for each family
    headline = {"tuned": True, "tab_r3": True, "gnn_3seed": True}
    d["is_headline_run"] = d.run.map(lambda r: bool(headline.get(r, False)))
    _w(d, out, "05_model_scores.csv")

    # ---------------------------------------------------------- 6/7 md / energy
    ren = {"비교": "comparison", "기준모델": "baseline_model",
           "기준MAE": "baseline_mae", "추가모델": "augmented_model",
           "추가MAE": "augmented_mae", "차이": "delta_mae",
           "기준시드폭": "baseline_seed_spread", "추가시드폭": "augmented_seed_spread"}
    d = pd.read_csv(tab / "06_MD_추가효과.csv").rename(columns=ren)
    d["comparison"] = "static+ligand -> +MD summary"
    _w(d, out, "06_md_effect.csv")
    d = pd.read_csv(tab / "07_에너지_추가효과.csv").rename(columns=ren)
    d["comparison"] = d["comparison"].map({
        "→ +에너지": "static+ligand -> +energy",
        "→ +에너지(셔플)": "static+ligand -> +energy (SHUFFLED control)"})
    _w(d, out, "07_energy_effect.csv")

    # ---------------------------------------------------------- 8 error summary
    p = pd.read_csv(tab / "08_실제값_예측값.csv")
    rows, hist = [], []
    for fold, g in p.groupby("fold"):
        err = (g.y_pred - g.y_true).to_numpy()
        ae = np.abs(err)
        rows.append(dict(
            fold=fold, n_systems=len(g), mae=ae.mean(),
            rmse=float(np.sqrt((err ** 2).mean())),
            pearson_r=float(np.corrcoef(g.y_true, g.y_pred)[0, 1]),
            spearman_r=float(pd.Series(g.y_true).corr(pd.Series(g.y_pred),
                                                      method="spearman")),
            abs_err_p25=float(np.percentile(ae, 25)),
            abs_err_p50=float(np.percentile(ae, 50)),
            abs_err_p75=float(np.percentile(ae, 75)),
            abs_err_p90=float(np.percentile(ae, 90)),
            frac_within_1_log=float((ae <= 1.0).mean()),
            frac_within_2_log=float((ae <= 2.0).mean())))
        edges = np.arange(0, 5.5, 0.5)
        counts, _ = np.histogram(ae, bins=edges)
        for lo, hi, c in zip(edges[:-1], edges[1:], counts):
            hist.append(dict(fold=fold, abs_err_low=lo, abs_err_high=hi,
                             n_systems=int(c)))
    _w(pd.DataFrame(rows).sort_values("fold"), out, "08_error_summary.csv")
    _w(pd.DataFrame(hist), out, "08_error_histogram.csv")

    # ---------------------------------------------------------- 9 importance
    d = pd.read_csv(tab / "09_Feature_중요도.csv").rename(columns={"지표": "metric"})
    def _metric(s: str) -> str:
        if s.startswith("gain"):
            return "XGBoost gain"
        if s.startswith("SHAP"):
            return "SHAP |contribution|"
        if "순열" in s:
            return "permutation importance (val)"
        return s
    d["metric"] = d["metric"].map(_metric)
    _w(d, out, "09_feature_importance.csv")

    # ---------------------------------------------------------- 10 curves
    d = pd.read_csv(tab / "10_학습곡선.csv")
    d["trial"] = d["trial"].map({
        "기본설정(rank 0.1 · lr 1e-3 · dropout 0.1)":
            "default: rank loss 0.1, lr 1e-3, dropout 0.1",
        "순위손실 끔(rank 0)": "rank loss off",
        "dropout 0 · 순위손실 끔": "dropout 0, rank loss off",
        "lr 1e-2 · dropout 0 · 순위손실 끔": "lr 1e-2, dropout 0, rank loss off",
        "배치 전체(20) · dropout 0 · 순위손실 끔":
            "full batch (20), dropout 0, rank loss off",
        "★합 풀링(sum) · dropout 0 · 순위손실 끔":
            "sum pooling, dropout 0, rank loss off",
        "★합 풀링 + lr 1e-2": "sum pooling, lr 1e-2",
        "50개 · dropout 0 · 순위손실 끔": "50 complexes, dropout 0, rank loss off",
    })
    assert d["trial"].notna().all(), "untranslated trial name"
    _w(d, out, "10_gnn_training_curve.csv")

    # ---------------------------------------------------------- 11 collapse
    d = pd.read_csv(tab / "11_GNN_예측붕괴.csv").rename(columns={
        "모델": "variant", "예산": "budget", "SD비": "pred_sd_over_label_sd",
        "상관": "pearson_r", "성립": "learning_check_passed", "패널": "panel"})
    d["budget"] = d["budget"].map(lambda s: {
        "배치4": "effective batch 4", "배치32": "effective batch 32",
        "배치32·3시드": "effective batch 32, 3 seeds"}.get(s, s))
    d["panel"] = d["panel"].map({"왼쪽": "left", "오른쪽": "right"})
    _w(d, out, "11_gnn_learning_check.csv")

    # ---------------------------------------------------------- 12 similarity
    s = pd.read_csv(tab / "12_유사도_성능관계.csv")
    g = s.groupby("구간")
    d = pd.DataFrame(dict(
        max_identity_bin=[k for k, _ in g],
        n_systems=[len(v) for _, v in g],
        mean_abs_err=[v.ae.mean() for _, v in g],
        median_abs_err=[v.ae.median() for _, v in g],
    )).sort_values("max_identity_bin")
    _w(d, out, "12_similarity_vs_error.csv")

    # ---------------------------------------------------------- 13 GNN margins
    ren = {"실행": "run", "n짝": "n_pairs", "군집": "n_clusters",
           "시드수": "n_seeds", "차이": "delta_mae_vs_static_ligand",
           "CI하": "ci_low", "CI상": "ci_high", "p순열": "p_permutation",
           "p_BH": "p_bh", "판정": "verdict"}
    frames = []
    for fold, rel in [("external_test", "20261201_teachers_b32v2"),
                      ("test", "20261201_teachers_b32v2_test")]:
        v = pd.read_csv(aud / rel / "verdicts_vs_static_ligand.csv").rename(columns=ren)
        v["fold"] = fold
        frames.append(v)
    d = pd.concat(frames, ignore_index=True)
    d["run"] = d["run"].map({"옛": "before fix (40 epochs, no early stop)",
                             "새(전체시드)": "after fix (early stop, 150 epochs)",
                             "새(실패시드 제외)": "after fix, failed seeds dropped"})
    d["verdict"] = d["verdict"].map(lambda s: {
        "static_ligand 보다 못함": "worse than static_ligand",
        "엇갈림(CI만): static_ligand 보다 못함":
            "split decision (CI only): worse than static_ligand"}.get(s, s))
    d = d[["fold", "run", "model", "n_pairs", "n_clusters", "n_seeds",
           "delta_mae_vs_static_ligand", "ci_low", "ci_high",
           "p_permutation", "p_bh", "verdict"]]
    _w(d, out, "13_gnn_vs_baseline_margins.csv")

    # ---------------------------------------------------------- 14 split effect
    cold = pd.read_csv(tab / "05_모델별_MAE_RMSE.csv")
    cold = cold[(cold.fold == "external_test") & (cold.run == "tab_r3")]
    t = pd.read_csv(aud / "20261130_phase4/time2014_external.csv")
    keep = ["static_ligand", "static_ligand_md", "full_tabular", "train_median"]
    rows = []
    for m in keep:
        c = cold[cold.model == m]
        r = t[t.model == m]
        if len(c) and len(r):
            rows.append(dict(
                model=m,
                cold_protein_mae=float(c.mae_predavg.iloc[0]),
                cold_protein_ci_low=float(c.mae_ci_low.iloc[0]),
                cold_protein_ci_high=float(c.mae_ci_high.iloc[0]),
                time2014_mae=float(r.mae_pooled.iloc[0]),
                time2014_ci_low=float(r.mae_ci_low.iloc[0]),
                time2014_ci_high=float(r.mae_ci_high.iloc[0]),
                delta=float(c.mae_predavg.iloc[0]) - float(r.mae_pooled.iloc[0])))
    d = pd.DataFrame(rows)
    _w(d, out, "14_split_effect.csv")

    # ---------------------------------------------------------- 15 data ladder
    ren = {"단": "rung", "시드수": "n_seeds", "시드별MAE": "mae_per_seed",
           "예측평균MAE": "mae_pred_average", "CI하": "ci_low", "CI상": "ci_high",
           "시드폭": "seed_spread", "군집": "n_clusters", "제외시드": "dropped_seeds"}
    d = pd.read_csv(aud / "20261201_ladder/ladder_table.csv").rename(columns=ren)
    d["rung"] = d["rung"].map({"f025": "25% of train (602)",
                               "f050": "50% of train (1,205)",
                               "f100": "100% of train (2,410)"})
    _w(d, out, "15_data_ladder.csv")

    # ---------------------------------------------------------- 17 step control
    # The batch sweep alone cannot separate "larger batches" from "fewer steps".
    # These three runs hold the step count against the batch size.
    d = pd.read_csv(aud / "20261201_diagnose/step_control.csv")
    d = d[["label", "n_systems", "epochs", "batch_size", "n_steps_total",
           "final_mae", "best_mae", "final_pred_sd_over_label_sd", "memorised"]]
    d["label"] = ["n=20, batch 4, 1500 epochs", "n=50, batch 4, 1875 epochs",
                  "n=50, batch 32, 300 epochs"]
    _w(d, out, "17_step_control.csv")

    # ---------------------------------------------------------- feature example
    b = pd.read_csv(tab / "feature_example_blocks.csv")
    b.columns = ["block", "n_columns", "n_present", "n_missing", "missing_rate"]
    b["block"] = ["static interface geometry", "ligand descriptors",
                  "protein composition", "MD summary", "computed energy",
                  "fusion / cross-block", "meta and availability flags"]
    _w(b, out, "16_feature_example_blocks.csv")
    v = pd.read_csv(tab / "feature_example_values.csv")
    v.columns = ["block", "column", "value"]
    v["block"] = v["block"].map({
        "정적 계면 기하": "static interface geometry",
        "리간드 성질": "ligand descriptors",
        "MD 요약": "MD summary", "계산 에너지": "computed energy",
        "융합(교차)": "fusion / cross-block"})
    _w(v, out, "16_feature_example_values.csv")
    meta = json.loads((tab / "feature_example_meta.json").read_text())
    # The experimental pKd and the absolute error are dropped: both carry the
    # measured value for this complex. The model's own prediction is kept.
    pub = {
        "system_id": meta["system_id"],
        "fold": "external_test (never trained on)",
        "predicted_pKd_static_ligand_mean_of_3_seeds":
            meta["예측 pKd (static_ligand · 시드 3개 평균)"],
        "experimental_pKd": "withheld: individual PDBbind measurement",
        "n_feature_columns_total": meta["전체 Feature 열"],
        "n_feature_columns_present": meta["이 복합체에서 값이 있는 열"],
        "has_md": meta["has_md"], "has_energy": meta["has_energy"],
        "md_n_replicas": meta["md_n_replicas"],
    }
    (out / "16_feature_example_meta.json").write_text(
        json.dumps(pub, indent=2) + "\n", encoding="utf-8")
    print(f"  {'16_feature_example_meta.json':38s} (label withheld)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
