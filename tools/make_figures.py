"""Render every figure in results/figures/ from the CSVs in results/tables/.

Self-contained: it reads nothing but the published tables, so anyone who clones
this repository can reproduce all of the figures without the licensed datasets.

    python tools/make_figures.py

Design rules applied to every panel
-----------------------------------
* one hue per series, assigned by entity and never by rank: blue = tabular
  XGBoost, orange = graph neural network, gray = baseline / negative control;
* no second y-axis anywhere -- two quantities means two panels;
* a bar always starts at zero; where the interesting range does not include
  zero (MAE around 1.1) the mark is a dot with its confidence interval instead;
* hairline solid grid, thin marks, no borders around marks;
* dashes are reserved for a real reference line (zero, a pass threshold);
* every figure names its source table in the footnote, so each figure has a
  machine-readable twin.
"""
from __future__ import annotations

import pathlib
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
TAB = ROOT / "results/tables"
FIG = ROOT / "results/figures"

# --- palette ---------------------------------------------------------------
# Light-mode categorical slots 1-3 of the reference palette. Checked as a set
# with the all-pairs rule: worst CVD separation dE 12.6, worst normal-vision
# separation dE 23.0, both clear of the floors. Orange and aqua sit below 3:1
# against white, so every figure that uses them also ships readable labels and
# a CSV twin.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, INK, SUBINK, GRID = "#9c9c9c", "#191919", "#666666", "#e7e7e7"
CRITICAL = "#dc3c3d"

matplotlib.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 9.5, "axes.titlelocation": "left",
    "axes.labelsize": 8.5, "axes.labelcolor": SUBINK,
    "axes.edgecolor": GRID, "axes.linewidth": 0.8,
    "xtick.color": SUBINK, "ytick.color": SUBINK,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
    "legend.frameon": False, "legend.fontsize": 8,
    "figure.constrained_layout.use": True,
})

GNN_PREFIX = ("teacher", "student", "p2_", "p3_", "frame_", "md_summary",
              "static_crystal")
COLOR = {"tabular": BLUE, "gnn": ORANGE, "baseline": GRAY}
LABEL = {"tabular": "XGBoost on tabular features", "gnn": "graph neural network",
         "baseline": "train-median baseline"}
BLOCK = {"ecfp4": "ECFP4 fingerprint", "st": "static interface (st_)",
         "lig": "ligand descriptors (lig_)", "md": "MD summary (md_)",
         "en": "computed energy (en_)", "fus": "fusion (fus_)",
         "has": "availability flags"}


def family(model: str) -> str:
    if model == "train_median":
        return "baseline"
    return "gnn" if model.startswith(GNN_PREFIX) else "tabular"


def style(ax, xgrid=True, ygrid=False):
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=xgrid)
    ax.grid(axis="y", visible=ygrid)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    return ax


def foot(fig, text: str, width: int = 118) -> None:
    fig.supxlabel("\n".join(textwrap.wrap(text, width)), fontsize=6.6,
                  color=SUBINK, ha="left", x=0.0)


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"  {name}")


def barlabels(ax, values, ys, fmt="{:,.0f}", color=INK):
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    for v, y in zip(values, ys):
        ax.text(v + span * 0.012, y, fmt.format(v), va="center", ha="left",
                fontsize=7.6, color=color)


# ---------------------------------------------------------------- 01 inventory
def fig01() -> None:
    d = pd.read_csv(TAB / "01_data_inventory.csv").sort_values("count")
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    y = np.arange(len(d))
    ax.barh(y, d["count"], height=0.62, color=BLUE)
    ax.set_yticks(y, d.item)
    ax.set_xlim(0, d["count"].max() * 1.18)
    barlabels(ax, d["count"].to_numpy(), y)
    ax.set_xlabel("number of records")
    ax.set_title("1  Data assembled, by source")
    style(ax)
    foot(fig, "PDBbind v2020 general index + AI3/PLAS V2 (MD trajectories, MM-PBSA "
              "energies) · counts measured on the local copies, not quoted from the "
              "dataset pages · table 01_data_inventory.csv")
    save(fig, "01_data_inventory.png")


# ----------------------------------------------------------------- 02 curation
def fig02() -> None:
    d = pd.read_csv(TAB / "02_curation.csv")
    r = d[d.kind == "reason"].sort_values("count")
    fig, ax = plt.subplots(figsize=(7.0, 2.5))
    y = np.arange(len(r))
    colors = [CRITICAL if s == "covalent_ligand_suspected" else BLUE
              for s in r.exclusion_reason]
    ax.barh(y, r["count"], height=0.6, color=colors)
    ax.set_yticks(y, r.exclusion_reason)
    ax.set_xscale("log")
    ax.set_xlim(0.7, r["count"].max() * 5)
    for v, yy in zip(r["count"], y):
        ax.text(v * 1.15, yy, f"{v:,}", va="center", fontsize=7.6, color=INK)
    ax.set_xlabel("systems excluded (log scale)")
    ax.set_title("2  Curation: 19,443 index records → 18,308 systems (−1,135)")
    ax.text(0.99, 0.10, "94.4% of all exclusions are suspected covalent ligands:\n"
                        "a covalent complex is a different phenomenon, not a weak binder",
            transform=ax.transAxes, ha="right", fontsize=7.4, color=CRITICAL)
    style(ax)
    foot(fig, "every exclusion is written to exclusions.parquet with its reason, so "
              "the count is auditable rather than asserted · table 02_curation.csv")
    save(fig, "02_curation.png")


# -------------------------------------------------------------------- 03 folds
def fig03() -> None:
    d = pd.read_csv(TAB / "03_fold_summary.csv")
    order = ["external_test", "test", "val", "train"]
    d = d.set_index("fold").loc[order].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.4), sharey=True)
    y = np.arange(len(d))
    colors = [ORANGE, BLUE, BLUE, BLUE]
    ax = axes[0]
    ax.barh(y, d.n_systems, height=0.6, color=colors)
    ax.set_yticks(y, d.fold)
    ax.set_xlim(0, d.n_systems.max() * 1.25)
    barlabels(ax, d.n_systems.to_numpy(), y)
    ax.set_xlabel("systems carrying a pKd label")
    ax.set_title("3a  Fold sizes")
    style(ax)
    ax = axes[1]
    for i, r in d.iterrows():
        ax.errorbar(r.label_mean, i, xerr=r.label_sd, fmt="o", ms=6,
                    color=colors[i], ecolor=GRID, elinewidth=3, capsize=0)
    ax.set_xlim(3.4, 8.2)
    ax.set_xlabel("pKd:  mean ± 1 sd")
    ax.set_title("3b  Label distribution, fold by fold")
    style(ax)
    foot(fig, "cold_protein split: no protein cluster and no ligand cluster is shared "
              "between external_test and any training system, which cost 9,139 systems "
              "(50.7%) · external_test = CASF-2016 core, uncensored pKd only · per-fold "
              "minimum and maximum are withheld, being single measured values · "
              "table 03_fold_summary.csv")
    save(fig, "03_folds.png")


# ----------------------------------------------------------- 04 feature blocks
def fig04() -> None:
    d = pd.read_csv(TAB / "04_feature_blocks.csv").sort_values("n_columns")
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    y = np.arange(len(d))
    ax.barh(y, d.n_columns, height=0.62, color=BLUE)
    ax.set_yticks(y, d.block)
    ax.set_xlim(0, d.n_columns.max() * 1.22)
    barlabels(ax, d.n_columns.to_numpy(), y)
    ax.set_xlabel("number of columns")
    ax.set_title("4  Tabular feature blocks: 455 columns, plus ECFP4 (2,048 bits)")
    ax.text(0.99, 0.08, "graph input: 46 node features (+15 dynamic), 19 edge features",
            transform=ax.transAxes, ha="right", fontsize=7.4, color=SUBINK)
    style(ax)
    foot(fig, "column counts read from feature_registry.json of the pdbbind_all_r3 "
              "run · table 04_feature_blocks.csv")
    save(fig, "04_feature_blocks.png")


# ------------------------------------------------------------- 05 model scores
NICE = {
    "tuned_static": "tuned_static",
    "static_ligand": "static_ligand   ← deployed",
    "static_ligand_md": "static_ligand + MD",
    "static_ligand_energy": "static_ligand + energy",
    "full_tabular": "full_tabular  (all 455)",
    "teacher_sed": "teacher_sed  (designed model)",
    "teacher_dynamic": "teacher_dynamic",
    "train_median": "train_median  (floor)",
}


def fig05() -> None:
    d = pd.read_csv(TAB / "05_model_scores.csv")
    d = d[d.is_headline_run]
    order = list(d[d.fold == "external_test"]
                 .sort_values("mae_predavg", ascending=False).model)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), sharey=True)
    for ax, fold, title in zip(
            axes, ["external_test", "test"],
            ["5a  external_test (n=107) — the defensible axis",
             "5b  test (n=757) — exploratory, see footnote"]):
        g = d[d.fold == fold].set_index("model").reindex(order)
        y = np.arange(len(g))
        for i, (m, r) in enumerate(g.iterrows()):
            c = COLOR[family(m)]
            ax.errorbar(r.mae_predavg, i,
                        xerr=[[r.mae_predavg - r.mae_ci_low],
                              [r.mae_ci_high - r.mae_predavg]],
                        fmt="o", ms=6, color=c, ecolor=c, elinewidth=1.6,
                        capsize=0, alpha=1.0)
            ax.text(r.mae_predavg, i + 0.30, f"{r.mae_predavg:.3f}",
                    ha="center", fontsize=7.2, color=INK)
        ax.set_yticks(y, [NICE.get(m, m) for m in order])
        ax.set_xlim(0.9, 1.9)
        ax.set_xlabel("MAE in pKd (lower is better) · line = 95% CI")
        ax.set_title(title)
        style(ax)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLOR[f])
               for f in ("tabular", "gnn", "baseline")]
    fig.legend(handles, [LABEL[f] for f in ("tabular", "gnn", "baseline")],
               loc="outside upper center", ncol=3)
    foot(fig, "cold_protein split · 95% CI from 2,000 protein-cluster bootstrap "
              "resamples · MAE of the 3-seed prediction average · the test fold shares "
              "ligands (Tanimoto 1.0, 159 systems) and proteins (identity \u22650.9, 46) "
              "with train, so only external_test is quoted as a result · "
              "the GNN rows are the earlier 40-epoch run, the only one with published "
              "absolute MAEs; the final retrain is in figure 11 and is further behind "
              "the baseline, and the two runs are never averaged · "
              "table 05_model_scores.csv")
    save(fig, "05_model_scores.png")


# ------------------------------------------------------- 06 md / energy effect
def fig06() -> None:
    md = pd.read_csv(TAB / "06_md_effect.csv")
    en = pd.read_csv(TAB / "07_energy_effect.csv")
    rows = []
    for d, block in ((md, "+ MD summary"), (en, "+ computed energy")):
        for _, r in d.iterrows():
            shuffled = "SHUFFLED" in str(r.augmented_model)
            fold = "external" if r.fold == "external_test" else "test"
            rows.append(dict(
                label=f"{block}{' (shuffled control)' if shuffled else ''}   ·   {fold}",
                delta=r.delta_mae,
                spread=max(r.baseline_seed_spread, r.augmented_seed_spread),
                shuffled=shuffled))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        ax.barh(i, 2 * r["spread"], left=-r["spread"], height=0.74, color=GRID,
                zorder=1)
        ax.scatter(r["delta"], i, s=42, zorder=3,
                   color=GRAY if r["shuffled"] else BLUE)
    ax.axvline(0, color=INK, lw=0.9, ls="--", zorder=2)
    ax.set_yticks(y, [r["label"] for r in rows])
    ax.set_xlim(-0.075, 0.075)
    ax.set_xlabel("ΔMAE against static_ligand · positive = adding the block made it worse")
    ax.set_title("6  Every effect of adding MD or energy lands inside the seed-noise band")
    handles = [plt.Line2D([], [], marker="o", ls="", color=BLUE),
               plt.Line2D([], [], marker="o", ls="", color=GRAY),
               plt.Rectangle((0, 0), 1, 1, color=GRID)]
    fig.legend(handles, ["measured effect", "shuffled negative control",
                         "spread of the same models across seeds"],
               loc="outside upper center", ncol=3)
    style(ax)
    foot(fig, "baseline = static_ligand (crystal interface + ligand descriptors + "
              "ECFP4) · all 16 paired comparisons were indistinguishable after BH-FDR "
              "correction · the shuffled energies score like the real ones, which is a "
              "stronger statement than “it did not help”: the block was not used · "
              "tables 06_md_effect.csv, 07_energy_effect.csv")
    save(fig, "06_md_and_energy_effect.png")


# ------------------------------------------------------- 07 error distribution
def fig07() -> None:
    h = pd.read_csv(TAB / "08_error_histogram.csv")
    s = pd.read_csv(TAB / "08_error_summary.csv").set_index("fold")
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    width = 0.22
    for i, (fold, color) in enumerate([("test", BLUE),
                                       ("external_test", ORANGE)]):
        g = h[h.fold == fold]
        frac = g.n_systems / g.n_systems.sum()
        ax.bar(g.abs_err_low + 0.25 + (i - 0.5) * width, frac, width=width,
               color=color,
               label=f"{fold}  (n={int(s.loc[fold].n_systems)}, "
                     f"MAE {s.loc[fold].mae:.3f})")
    for fold, color in [("test", BLUE), ("external_test", ORANGE)]:
        ax.axvline(s.loc[fold].abs_err_p50, color=color, lw=1.0, ls="--")
    ax.annotate("median |error|", xy=(s.loc["external_test"].abs_err_p50, 0.27),
                xytext=(2.0, 0.27), fontsize=7.4, color=SUBINK, va="center",
                arrowprops=dict(arrowstyle="-", color=SUBINK, lw=0.7))
    ax.set_xlabel("absolute error in pKd")
    ax.set_ylabel("fraction of systems")
    ax.set_title("7  Error distribution of the deployed model")
    ax.set_xlim(0, 5)
    ax.legend(loc="upper right")
    style(ax, xgrid=False, ygrid=True)
    foot(fig, "static_ligand, 3-seed prediction average, cold_protein split · within "
              f"1 log unit: test {s.loc['test'].frac_within_1_log:.0%}, external "
              f"{s.loc['external_test'].frac_within_1_log:.0%} · one log unit is a "
              "tenfold difference in affinity, so this is a ranking aid and not a "
              "measurement · individual measured values are not published: this is a "
              "binned aggregate · tables 08_error_histogram.csv, 08_error_summary.csv")
    save(fig, "07_error_distribution.png")


# --------------------------------------------------------- 08 group importance
def fig08() -> None:
    d = pd.read_csv(TAB / "09_feature_importance.csv")
    d = d[d.model == "full_tabular"]           # the one model holding all 7 blocks
    gain = d[d.metric == "XGBoost gain"].set_index("group").gain_share
    shap = d[d.metric == "SHAP |contribution|"].set_index("group").shap_share
    perm = d[d.metric == "permutation importance (val)"].set_index("group")
    order = list(gain.sort_values().index)
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.9), sharey=True)
    y = np.arange(len(order))
    for ax, series, err, title, xlabel in [
            (axes[0], gain.reindex(order), None,
             "8a  XGBoost gain share\n“did the model use the block?”",
             "share of total gain"),
            (axes[1], shap.reindex(order), None,
             "8b  SHAP |contribution| share\n“did it move the predictions?”",
             "share of |contribution|"),
            (axes[2], perm.delta_mae.reindex(order), perm.sd.reindex(order),
             "8c  Permutation importance on val\n“does breaking it cost accuracy?”",
             "ΔMAE when the block is shuffled")]:
        ax.barh(y, series.to_numpy(), height=0.6, color=BLUE)
        if err is not None:
            ax.errorbar(series.to_numpy(), y, xerr=err.to_numpy(), fmt="none",
                        ecolor=INK, elinewidth=1.0, alpha=0.5)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        style(ax)
    axes[0].set_yticks(y, [BLOCK.get(g, g) for g in order])
    md_gain, en_gain = gain.get("md", 0), gain.get("en", 0)
    md_perm, en_perm = perm.delta_mae.get("md", 0), perm.delta_mae.get("en", 0)
    axes[2].text(0.97, 0.06,
                 f"MD {md_perm:+.3f}   energy {en_perm:+.3f}",
                 transform=axes[2].transAxes, ha="right", fontsize=7.4,
                 color=CRITICAL)
    foot(fig, f"full_tabular (455 columns + ECFP4), pdbbind_all_r3 run · SHAP from "
              f"XGBoost pred_contribs, not the shap package · permutation on val, 5 "
              f"repeats, bars = sd · the metrics disagree on purpose: the MD block "
              f"takes {md_gain:.0%} of the gain and the energy block {en_gain:.0%}, yet "
              f"shuffling them changes MAE by {md_perm:+.3f} and {en_perm:+.3f} pKd — "
              f"used, but redundant · table 09_feature_importance.csv")
    save(fig, "08_feature_importance.png")


# ------------------------------------------------------------ 09 training curve
def fig09() -> None:
    d = pd.read_csv(TAB / "10_gnn_training_curve.csv")
    trials = [t for t in dict.fromkeys(d.trial)][:3]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.8))
    for i, t in enumerate(trials):
        g = d[d.trial == t]
        c = [BLUE, ORANGE, AQUA][i]
        axes[0].plot(g.epoch, g.train_loss, lw=1.4, color=c, label=t)
        axes[1].plot(g.epoch, g.pred_sd_over_label_sd, lw=1.4, color=c, label=t)
    axes[0].set_title("9a  Training loss falls")
    axes[0].set_ylabel("train loss")
    axes[1].set_title("9b  …while the predictions stay almost constant")
    axes[1].set_ylabel("prediction sd ÷ label sd")
    axes[1].axhline(0.10, color=CRITICAL, lw=1.0, ls="--")
    axes[1].text(0.98, 0.13, "pre-registered pass line (0.10)", ha="right",
                 transform=axes[1].transAxes, fontsize=7.4, color=CRITICAL)
    for ax in axes:
        ax.set_xlabel("epoch")
        style(ax, xgrid=False, ygrid=True)
    fig.legend(loc="outside upper center", ncol=1,
               handles=axes[0].get_legend_handles_labels()[0],
               labels=axes[0].get_legend_handles_labels()[1])
    foot(fig, "StaticGNN, pdbbind_all cold_protein split, diagnostic runs · a model "
              "that answers the training-set median for every complex reaches a "
              "respectable loss, so loss alone cannot tell you the model learned "
              "anything · table 10_gnn_training_curve.csv")
    save(fig, "09_gnn_training_curve.png")


# ----------------------------------------------------------- 10 learning check
def fig10() -> None:
    d = pd.read_csv(TAB / "11_gnn_learning_check.csv")
    left = d[(d.panel == "left") & d.pred_sd_over_label_sd.notna()
             & (d.fold == "test")]
    right = d[d.panel == "right"].dropna(subset=["batch_size"])
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.0), width_ratios=[1.3, 1])

    ax = axes[0]
    variants = list(dict.fromkeys(left.variant))
    budgets = [("effective batch 4", GRAY, "effective batch size 4 (as first run)"),
               ("effective batch 32", BLUE, "effective batch size 32 (fixed)")]
    w = 0.34
    for i, (b, color, lab) in enumerate(budgets):
        vals, pos = [], []
        for j, v in enumerate(variants):
            g = left[(left.variant == v) & (left.budget == b)]
            if len(g):
                vals.append(float(g.pred_sd_over_label_sd.iloc[0]))
                pos.append(j + (0.5 - i) * w)
        ax.barh(pos, vals, height=w * 0.88, color=color, label=lab)
    ax.axvline(0.10, color=CRITICAL, lw=1.0, ls="--")
    ax.text(0.106, len(variants) - 1.45, "pass line 0.10", fontsize=7.4,
            color=CRITICAL)
    ax.set_yticks(range(len(variants)), variants)
    ax.set_xlabel("prediction sd ÷ label sd  (test fold)")
    ax.set_title("10a  Seven of eight variants answered a constant")
    ax.legend(loc="lower right")
    style(ax)

    ax = axes[1]
    for n, color, marker in [(20.0, BLUE, "o"), (50.0, ORANGE, "s")]:
        g = right[right.n_systems == n].sort_values("batch_size")
        # Every run is drawn, including the pair that repeats batch 20 with the
        # same settings and the same seed: the gap between those two points is
        # the run-to-run noise this diagnostic has to be read against.
        ax.scatter(g.batch_size, g.final_mae, marker=marker, s=38, color=color,
                   zorder=3, label=f"memorise {int(n)} complexes")
        m = g.groupby("batch_size", as_index=False).final_mae.mean()
        ax.plot(m.batch_size, m.final_mae, lw=1.3, color=color, zorder=2)
    dup = right[right.duplicate_run == True]  # noqa: E712
    if len(dup):
        ax.annotate("same settings, same seed,\nrun twice",
                    xy=(float(dup.batch_size.iloc[0]), float(dup.final_mae.min())),
                    xytext=(5.0, 0.38), fontsize=7.2, color=SUBINK,
                    arrowprops=dict(arrowstyle="-", color=SUBINK, lw=0.7))
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 8, 16, 32], ["4", "8", "16", "32"])
    ax.set_xlabel("batch size  (fewer, larger steps →)")
    ax.set_ylabel("final MAE on those complexes")
    ax.set_title("10b  The cause is optimisation, not broken code")
    ax.legend(loc="upper right")
    style(ax, xgrid=False, ygrid=True)
    foot(fig, "left: the Phase 2 and Phase 3 variants, one seed each · right: the same "
              "code asked to memorise 20 and 50 complexes with no validation — with 50 "
              "complexes, batch 4 ends at MAE 1.475 after 3,900 steps and batch 32 at "
              "0.351 after 600, so gradients and wiring are fine and the collapse is an "
              "optimisation failure · holding steps constant (table 17_step_control.csv) "
              "gives 0.084 at batch 32 · the pass line was registered before the runs · "
              "table 11_gnn_learning_check.csv")
    save(fig, "10_gnn_learning_check.png")


# --------------------------------------------------------------- 11 GNN margin
def fig11() -> None:
    d = pd.read_csv(TAB / "13_gnn_vs_baseline_margins.csv")
    runs = [("before fix (40 epochs, no early stop)", GRAY, "before the fix"),
            ("after fix (early stop, 150 epochs)", ORANGE, "after the fix")]
    models = ["teacher_sed_SHUFFLED", "teacher_sed", "teacher_dynamic",
              "teacher_static"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9), sharey=True, sharex=True)
    for ax, fold, title in zip(axes, ["external_test", "test"],
                               ["11a  external_test (n=107)", "11b  test (n=757)"]):
        for i, (run, color, lab) in enumerate(runs):
            g = d[(d.fold == fold) & (d.run == run)].set_index("model")
            g = g.reindex([m for m in models if m in g.index])
            y = np.arange(len(g)) + (0.5 - i) * 0.3
            ax.errorbar(g.delta_mae_vs_static_ligand, y,
                        xerr=[g.delta_mae_vs_static_ligand - g.ci_low,
                              g.ci_high - g.delta_mae_vs_static_ligand],
                        fmt="o", ms=5.5, lw=0, elinewidth=1.4, capsize=0,
                        color=color, label=lab if ax is axes[0] else None)
        ax.axvline(0, color=INK, lw=0.9, ls="--")
        ax.set_yticks(range(len(models)), models)
        ax.set_xlim(-0.03, 0.47)
        ax.set_xlabel("ΔMAE against static_ligand  (>0 = worse than XGBoost)")
        ax.set_title(title)
        style(ax)
    fig.legend(loc="outside upper center", ncol=2)
    foot(fig, "paired per-complex differences, 3 seeds, 2,000 protein-cluster "
              "bootstrap resamples, BH-FDR over the comparison family · the fix added "
              "early stopping and raised the epoch cap from 40 to 150, which removed "
              "the constant-prediction failure (11 of 60 fits → 0 of 36) · every "
              "variant stays on the losing side of zero in both runs, and teacher_sed "
              "got further from zero on external after the fix (+0.149 → +0.241) · "
              "table 13_gnn_vs_baseline_margins.csv")
    save(fig, "11_gnn_vs_baseline_margins.png")


# -------------------------------------------------------------- 12 split effect
def fig12() -> None:
    d = pd.read_csv(TAB / "14_split_effect.csv").iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    y = np.arange(len(d))
    series = [("cold_protein_mae", "cold_protein_ci_low", "cold_protein_ci_high",
               BLUE, "cold_protein: 0 of 285 external systems share a protein cluster with train"),
              ("time2014_mae", "time2014_ci_low", "time2014_ci_high", ORANGE,
               "time2014: 237 of 285 do (83.2%, across 40 shared clusters)")]
    for i, (col, lo, hi, color, label) in enumerate(series):
        pos = y + (0.5 - i) * 0.3
        ax.errorbar(d[col], pos, xerr=[d[col] - d[lo], d[hi] - d[col]],
                    fmt="o", ms=6, lw=0, elinewidth=1.5, capsize=0, color=color,
                    label=label)
    ax.set_yticks(y, d.model)
    ax.set_xlim(0.8, 2.0)
    ax.set_xlabel("MAE on the same 107 external complexes")
    ax.set_title("12  One preprocessing choice moved the score further than any model did")
    style(ax)
    sl = d[d.model == "static_ligand"].iloc[0]
    tm = d[d.model == "train_median"].iloc[0]
    ax.text(0.015, 0.05, f"static_ligand: {sl.delta:+.3f} log\n"
                         f"train_median control: {tm.delta:+.3f} log",
            transform=ax.transAxes, fontsize=7.6, color=INK, va="bottom")
    fig.legend(loc="outside upper center", ncol=1)
    foot(fig, "same model, same 107 external complexes, two ways of building the "
              "training pool · contamination counts from "
              "evidence/20261130_phase4/time_split_audit.json · the label-free control "
              "(train_median) barely moves, so the gap is cluster overlap and not a "
              "difference in label distribution · every effect of an input block "
              "measured in this project was ≤0.06 · table 14_split_effect.csv")
    save(fig, "12_split_effect.png")


# --------------------------------------------------------------- 13 data ladder
def fig13() -> None:
    d = pd.read_csv(TAB / "15_data_ladder.csv")
    xs = {"25% of train (602)": 602, "50% of train (1,205)": 1205,
          "100% of train (2,410)": 2410}
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 2.7))
    for ax, fold, title in zip(axes, ["test", "external_test"],
                               ["13a  test (n=757)", "13b  external_test (n=107)"]):
        g = d[d.fold == fold].copy()
        g["x"] = g.rung.map(xs)
        g = g.sort_values("x")
        ax.errorbar(g.x, g.mae_pred_average, yerr=g.seed_spread, fmt="o-", ms=6,
                    lw=1.4, color=BLUE, ecolor=GRID, elinewidth=3, capsize=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(list(xs.values()), ["602", "1,205", "2,410"])
        ax.set_xlabel("training complexes")
        ax.set_ylabel("MAE in pKd")
        ax.set_title(title)
        style(ax, xgrid=False, ygrid=True)
    foot(fig, "static GNN, 3 seeds per rung, prediction average · bars = seed-to-seed "
              "spread · of 22 comparisons exactly one survived BH-FDR, and its "
              "direction was “more data, worse score” · this is not evidence that more "
              "data cannot help: it is evidence that this ladder cannot detect it · "
              "table 15_data_ladder.csv")
    save(fig, "13_data_ladder.png")


# ----------------------------------------------------------- 14 similarity bins
def fig14() -> None:
    d = pd.read_csv(TAB / "12_similarity_vs_error.csv")
    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    x = np.arange(len(d))
    ax.bar(x - 0.17, d.mean_abs_err, width=0.32, color=BLUE, label="mean |error|")
    ax.bar(x + 0.17, d.median_abs_err, width=0.32, color=AQUA,
           label="median |error|")
    for i, r in d.reset_index().iterrows():
        ax.text(i, 0.05, f"n={int(r.n_systems)}", ha="center", fontsize=7.4,
                color="#ffffff")
    ax.set_xticks(x, d.max_identity_bin)
    ax.set_xlabel("highest sequence identity to any training protein")
    ax.set_ylabel("absolute error in pKd")
    ax.set_title("14  Error against similarity to the training proteins (external_test)")
    ax.legend(loc="upper right")
    style(ax, xgrid=False, ygrid=True)
    foot(fig, "static_ligand on external_test · every one of the 107 complexes sits "
              "below identity 0.44 and none reaches the 0.9 that would count as the "
              "same protein, which is what makes this fold defensible · with 15 to 53 "
              "systems per bin no trend is claimed · table 12_similarity_vs_error.csv")
    save(fig, "14_similarity_vs_error.png")


def main() -> int:
    print(f"figures -> {FIG}")
    for f in (fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09,
              fig10, fig11, fig12, fig13, fig14):
        f()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
