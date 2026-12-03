# SED-GNN — Structure, Energy and Dynamics for binding-affinity prediction

Predicting protein–ligand binding affinity (pKd) from a crystal structure, a
bound-state MD ensemble and computed energy terms — and measuring, honestly,
whether the dynamics and the energies help at all.

**No consistent improvement was observed.** The model that scores best is the
simplest one in the repository, and this README says so in the same place it
reports the scores.

| | |
|---|---|
| Deployed model | `static_ligand` — XGBoost on 24 interface-geometry + 12 ligand descriptors + ECFP4 |
| External MAE | **1.237 pKd** [1.051, 1.448] vs **1.565** for the train-median floor (n = 107, CASF-2016 core) |
| Designed model (`teacher_sed`, GNN + MD + energy) | **loses** to that baseline by +0.241 pKd on external, after the final retrain (BH-adjusted p = 0.0008) |
| Hypotheses H1 (MD helps), H2 (energy helps), H3 (the two together help) | **none confirmed** |
| Largest measured difference in the whole project | changing how the training pool is built: 0.181 pKd, against ≤0.06 for any input block |

---

## Project Overview

Binding affinity is usually predicted from a single static structure. A bound
complex is not static, so the project asked whether adding **bound-state
molecular dynamics** and **computed MM-PBSA energy components** to a graph
neural network beats a plain tabular baseline on a split that does not let the
model see its test proteins during training.

Three deliverables: a reproducible pipeline (18,308 curated complexes), a set of
models with controls for every claim, and a verification layer that caught six
of this project's own conclusions and forced them to be withdrawn or relabelled
(listed in [`docs/RESULTS.md`](docs/RESULTS.md) §8).

![Data assembled](results/figures/01_data_inventory.png)

## Research Objective

Written down before the experiments (`docs/ko/specs/EXPERIMENTS.md` §1):

| | Hypothesis | Outcome |
|---|---|---|
| **H1** | adding MD-ensemble summaries beats static structure alone | **not confirmed** — every effect inside the seed-noise band |
| **H2** | adding computed energy components helps | **not confirmed** — the real energy block and a shuffled one are not distinguishable here |
| **H3** | the two together beat either alone | **not confirmed** — `teacher_sed` does not beat `teacher_dynamic` or `teacher_static`, and all three lose to the tabular baseline |

A wording note, because the repository is not tidy about it: the final reports
restate H3 as *"atom-level MD resolution beats system-level summaries"*, which
is a different question that was also tested and also not confirmed (BH-adjusted
p = 0.81). Both readings are reported in
[`docs/ko/FINAL_REPORT.md`](docs/ko/FINAL_REPORT.md).

"Not confirmed" is not "disproved". The sample has limited power, and the
project says which of the two it measured: see [Limitations](#limitations).

## Development Pipeline

```mermaid
flowchart LR
  A[PDBbind v2020<br/>19,443 index records] --> B[curate<br/>18,308 systems]
  A2[AI3/PLAS V2<br/>trajectories + MM-PBSA] --> C
  B --> C[join by complex id<br/>composition-verified]
  C --> D[cold-protein split<br/>9,139 systems discarded]
  D --> E[features<br/>455 tabular cols + ECFP4<br/>graphs: 46 node / 19 edge]
  E --> F[models<br/>XGBoost · GNN · distillation<br/>+ negative controls]
  F --> G[cluster bootstrap CI<br/>BH-FDR over the family]
  G --> H[audit layer<br/>recompute · leakage · seed spread]
```

Each stage is one CLI command and writes a provenance manifest (config hash, git
revision, package versions, hardware) next to its outputs.

## Data Collection & Curation

| Source | Role | Count |
|---|---|---|
| PDBbind v2020 general + refined | crystal structures, **experimental** pKd | 19,443 → **18,308** systems |
| AI3 / PLAS version 2 | MD trajectories, 3 replicas × 40 frames | **2,581** complexes |
| AI3 MM-PBSA | energy components per frame | **7,278** complexes (39.8%) |
| CASF-2016 core | external evaluation, uncensored pKd only | **107** of 285 |

![Curation](results/figures/02_curation.png)

Decisions that mattered more than they look:

* **pKd, pKi and pIC50 are never pooled.** Different assays, different rulers.
* **Censored measurements (`>`, `<`) are dropped**, not imputed.
* **Covalent-ligand suspects are excluded** (ligand–protein minimum distance
  < 1.85 Å): 94.4% of all exclusions. A covalent complex is a different
  phenomenon, not a tight binder.
* **The cold-protein split discards 9,139 systems** (49.9% of 18,308; 50.7% of the non-external pool) — every system
  sharing a protein or ligand cluster with the external set. That is the price
  of an external fold where no complex reaches 0.9 sequence identity, or
  Tanimoto 1.0, against anything in training.

![Folds](results/figures/03_folds.png)

## Feature Engineering

![Feature blocks](results/figures/04_feature_blocks.png)

455 tabular columns in six blocks (plus availability flags) and a 2,048-bit
ECFP4 fingerprint; graphs carry 46 node features (+15 dynamic) and 19 edge
features. Worked example for one complex: [`results/tables/16_feature_example_values.csv`](results/tables/16_feature_example_values.csv).

Two choices worth copying:

* **Observation masks travel with the features.** "Measured zero" and "not
  measured" are different inputs and the model is told which is which.
* **Atom correspondence between two sources is solved by graph isomorphism, not
  by atom index.** Index order agreed for 24 of 2,535 complexes (0.9%); an
  index join would have silently attached the wrong atoms —
  [`docs/ko/data_sources.md`](docs/ko/data_sources.md).

## Model Architecture

| Family | Models | Purpose |
|---|---|---|
| Tabular (XGBoost) | `static_ligand`, `+md`, `+energy`, `full_tabular` | baselines, and in the end the winner |
| Tabular controls | `train_median`, `source_only`, `missingness_only`, `protein_only` | is the score coming from somewhere else? |
| Graph (≈0.5 M params) | `teacher_static`, `teacher_dynamic`, `teacher_sed` | H1 and H2 |
| Graph negative control | `teacher_sed_SHUFFLED` | dynamic/energy block shuffled across complexes |
| Distillation | `student_distilled` vs `student_control` | can privileged information be taught to a static-only student? |
| Frame encoder (Phase 2) | 6 frames → shared encoder → mean | MD as structure, not as summary |
| Auxiliary loss (Phase 3) | energy components as a side task | MD energy as supervision |

```
node features 46 + observation mask 46
  → MLP embedding (hidden 128, dropout 0.1)
  → InteractionLayer × 4   (neighbour messages + 19 edge features + their mask,
                            LayerNorm)
  → concat [ protein-node mean · ligand-node mean · interface-node mean    (3×128)
           · energy branch: MLP over [values, mask], gated to exactly 0
             when nothing is observed                                       (128)
           · tabular globals · 2 availability flags ]
  → MLP trunk (128) → one linear head per endpoint (pKd, pKi, pIC50)
```

Read off `src/sedgnn/models/teacher.py` and the config that ran, not from the
design note: the energy branch, the masks and the availability flags are part of
the model, and the gate on the energy branch is the reason "no energy data"
cannot be learned as a particular energy value.

## Training

| Setting | Value | Why |
|---|---|---|
| Split | `cold_protein`, representative linkage at identity ≥0.30 | single linkage puts 92.2% of systems into one group (`results/splits/pdbbind_all_registry_stats.json`), which makes a split meaningless; representative linkage leaves 5.3% |
| Folds | train 2,410 / val 796 / test 757 / external 107 | |
| Seeds | 3 (0, 1, 2) | with one seed you cannot separate "better model" from "luckier draw" |
| Early stopping, final teacher retrain | val MAE, **patience 40**, epoch cap **150**, batch 32 (`configs/pdbbind_all_teachers_b32v2.yaml`) | the run this replaced had **no early stopping at all** and kept the last epoch, so a seed that had collapsed was never filtered out |
| Early stopping, static-GNN path | val MAE, patience 12, epoch cap 60, batch 32 (`gnn:` block of `configs/pdbbind_all.yaml`) | that path always early-stopped; the retrain made the two arms match |
| Pooling | mean over three node subsets — protein, ligand, interface — concatenated (`distill.teacher.pooling: mean`) | parameter-free, so a difference against the static model cannot come from extra capacity. An attention variant was run separately (`configs/pdbbind_all_attention.yaml`) and scored worse |
| Preprocessing stats | computed on train only | otherwise val/test means leak in |
| Confidence intervals | 2,000 **protein-cluster** bootstrap resamples | row-level resampling makes them several times too narrow |
| Comparisons | paired per complex, then **BH-FDR** over the family | 8 of 20 comparisons reach raw p < 0.05; BH-FDR leaves **2** |

GNN training needs the CUDA environment: one epoch takes 18.6 s there and 417 s
on the CPU build.

## Results

![Model scores](results/figures/05_model_scores.png)

**The ranking is the result.** No graph model beats the tabular baseline, on
either fold, in either run.

The GNN points in figure 5 are from the earlier 40-epoch run, the only one whose
absolute MAEs with confidence intervals are published; the final retrained
teachers are reported as margins in figure 11 below, and they are *further* from
the baseline, not closer. The two are never averaged together.

![GNN vs baseline](results/figures/11_gnn_vs_baseline_margins.png)

The first version of this conclusion had an excuse available: the GNNs might
simply have been under-trained. So the training was fixed (early stopping added,
epoch cap 40 → 150) and the teachers re-run on three seeds. Two things came out
of it:

* **The constant-prediction failure in the teacher runs is gone.** Counting
  evaluations — one row per model × fold × seed — the old run failed the
  learning check on **11 of 60** and the retrain on **0 of 36**. The two
  denominators are not the same roster: the old run covered 6 models over 4
  folds, the retrain 4 models over 3 folds (the two distilled students were not
  re-run, and `train` was not re-scored). All 11 old failures were **seed 2**.
* **The ranking did not move.** `teacher_sed`'s margin behind the baseline on
  external went from +0.149 to **+0.241** (BH-adjusted p = 0.0008); its per-seed
  external MAE after the retrain is 1.4225–1.5247
  (`results/evidence/20261201_teachers_b32v2/learning_check_new.csv`).

Fixing the training therefore removed the excuse without changing the answer.
Phase 2 and Phase 3, a separate pair of experiments, are **not** in the same
state — see Validation.

### Did MD and energy do anything?

![MD and energy effect](results/figures/06_md_and_energy_effect.png)

Every effect lands inside the band that the same models span across random
seeds. The sharpest statement available is about the energy block, and it comes
from the negative control rather than from a score: replacing the energies with
values shuffled across complexes **does not make the model measurably worse**
(external MAE 1.2544 shuffled vs 1.2713 real, against 1.2366 for the baseline
without the block at all; the 0.017 gap between the two energy
arms is smaller than either arm's spread across seeds, 0.021 and 0.033).

That is evidence of *no detectable use of the real values*, which is weaker than
"the block was not used": a block can be used in a way that a 107-complex MAE
cannot resolve, and the shuffled arm keeps the block's marginal distribution and
its availability flags. What the control does rule out is the one claim the
project set out to make — that these energies carry information the geometry
does not.

![Feature importance](results/figures/08_feature_importance.png)

The three importance metrics disagree, and the disagreement is the finding: in
`full_tabular` the MD block takes 11% of the tree gain and the energy block 17%,
yet permuting either column block changes validation MAE by −0.000 and +0.006
pKd. **Used ≠ useful** — a split can be taken on a feature whose removal costs
nothing.

Why it costs nothing is *not* settled here. Redundancy with the interface-geometry
block is the explanation consistent with these numbers — the static block carries
42% of the SHAP mass and 0.17 pKd of permutation importance, the largest of any
block — but no experiment in this project tested it directly (for example by
training on the MD block alone, or on geometry with the interface features
removed). It is a hypothesis the measurements are compatible with, not a result.

### What the deployed model actually does

![Error distribution](results/figures/07_error_distribution.png)

MAE 1.237 pKd on external means the typical miss is about seventeen-fold in
affinity. 48% of external complexes land within one log unit. This is a ranking
aid, not a measurement.

`static_ligand` was deployed over the nominally best model (`tuned_static`,
1.218) because the 0.019 gap sits inside the 0.081 seed spread: not "better",
*indistinguishable* — and then the simpler, more stable model wins. Its serving
path reproduces the stored benchmark predictions to **0.00e+00** maximum
difference on 25 complexes.

### The largest effect was not a model

![Split effect](results/figures/12_split_effect.png)

Same model, same 107 external complexes, two ways of building the training pool:
0.181 pKd. No input block — MD, energy, the full 455 columns — moved the score by
more than 0.06. (Architecture is a different axis and does move further: the
graph models *lose* by 0.10 to 0.30.)

What the comparison does **not** establish is that similarity alone caused it.
The two designs differ in more than one way at once: the time-cutoff pool shares
40 protein clusters with the external set where `cold_protein` shares none (237
of 285 external systems affected), and it is also a larger and differently
composed pool (train 9,346 vs 6,219 systems before the pKd filter). One control
is in place and one is not:

* **In place.** A control that uses no features at all — `train_median`, which
  predicts the median of the *training labels* — moves by 0.003. So the two
  training pools have essentially the same label centre, and "the splits just
  have different labels" is ruled out. It is not a label-free control: it reads
  the training labels and nothing else.
* **Not in place.** The 0.181 comparison is not size-matched, so similarity and
  pool size are not separated within it.

A separate experiment does separate them, with a size-matched control. Dropping
every training system similar to the evaluation sets leaves 411 of 2,410; a
*random* 411 is the control. Of the baseline's 0.329 pKd margin over
`train_median` on external, averaged over three draws of that control: 0.076
(23%) is lost to the size cut alone, 0.168 (51%) to removing the similar systems,
and 0.084 (26%) survives both.

The split of the first two is unstable across the control draw — amount
16–35%, similarity 40–58%
(`results/evidence/20261201_items45/margin_decomposition_by_control_seed.csv`) —
so the honest form of the claim is directional: **similar training data is worth
more of the margin than training-set size is, by roughly two to one on average,
and that ordering holds in all three draws.** The single-seed "58% is similarity"
was quoted in an earlier draft of this project and withdrawn for exactly this
reason (`docs/RESULTS.md` §8). The part that does not move at all is the
remainder: 0.084 pKd of the margin survives both cuts.

More: [`docs/RESULTS.md`](docs/RESULTS.md) · full record (Korean):
[`docs/ko/FINAL_REPORT.md`](docs/ko/FINAL_REPORT.md)

## Validation

What stopped this repository from reporting things that were not true:

| Device | What it actually caught |
|---|---|
| **Pre-registered learning check** (prediction sd ≥ 10% of label sd) | 7 of 8 Phase 2/3 variants were answering a near-constant on every fold. Without it, constant predictors would have been compared by MAE and called "no difference". |
| **Negative controls** (shuffled energies, `protein_only`, `source_only`) | that the real energy values make no measurable difference against a shuffled copy of them; that the score is not target memorisation (permutation p = 0.82) |
| **BH-FDR correction** | 8 raw-significant comparisons → 2 |
| **Cluster bootstrap, not row bootstrap** | CIs several times wider, and one verdict flipped |
| **Audit recomputation from raw predictions** | 3 defects in stored verdict files — including a wrong FDR threshold that had reported **6** survivors where a correct one leaves 2; 2 conclusions withdrawn |
| **Prefilter recall measured, not assumed** | BLAST defaults missed 9.0% of qualifying pairs |
| **Three seeds** | the one positive result (distillation, −0.201) came from the most extreme of three seeds; its average effect is −0.058 and one seed points the other way |
| **Checkers tested against planted failures** | the release gate ships with 18 planted violations it must catch and 7 lookalikes it must not flag (`tests/unit/test_release_gate.py`) — a scanner that reads nothing also reports "clean" |

![GNN learning check](results/figures/10_gnn_learning_check.png)

Diagnosis before blame. Three things were measured on the collapsing model
(`results/evidence/20261201_diagnose/`):

1. **Gradients reach every parameter.** 58 of 58 float tensors move after one
   step, none with a zero gradient. So the collapse is not a detached graph.
2. **Mean pooling makes untrained systems nearly identical.** Over 20 complexes
   the minimum pairwise cosine between pooled embeddings is 0.98 and their
   between-system sd is 0.004 — against 5.19 with sum pooling. The signal
   separating complexes is small *before any training*.
3. **The same code can memorise a 20- and a 50-complex set** — but only at the
   larger batch sizes (16–20 and 32 respectively); at batch 4 and 8 it fails to
   fit even 20 complexes.

Together these say the collapse tracks the optimisation setting, batch size
above all, in a model whose pooled representation starts out poorly separated.
They do not identify a single cause, and the pooling observation is an untested
lead rather than a demonstrated mechanism. What they were enough for: the
Phase 2/3 conclusions were relabelled "comparisons of models that had not
converged" rather than reported as findings about MD.

**Phase 2/3 are still not fully resolved.** After the batch fix and three seeds,
on `external_test` with predictions averaged over seeds, 5 of the 8 variants pass
the learning check and **3 still fail** (`p2_frame_f1`, `p2_frame_f6`,
`p3_aux_shuffled`); on `test` all 8 pass. That is why the main retrain's "0 of
36" is reported above as a statement about the teacher runs only.

`pytest`: **318 passed, 15 skipped** (the skips need a GPU, the licensed PDBbind
copy, or a trained model). The documents were gated too: `scripts/check_report_numbers.py`
re-read every number quoted in the Korean reports against the run outputs and
exited non-zero on a mismatch — 25 documents, 0 mismatching lines at the final
run. It ships for reference and expects the working repository's layout, not the
renamed one here.

## Limitations

Short version; the full list is [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

* **Not usable for decisions.** 1.24 pKd of error is ~17× in affinity.
* **Only `external_test` (n = 107) is a result.** The test fold shares ligands
  (Tanimoto 1.0, 159) and proteins (identity ≥0.9, 46) with training.
* **Leakage through `val`.** 10 external complexes have a ≥0.9 identity
  neighbour in `val` (one at 1.000). Val drove early stopping and model
  selection, so a selection-level leak path exists and is not quantified.
* **Not comparable with published CASF numbers.** Those models train on the
  9,139 systems this split throws away.
* **Non-results are non-results.** Only H2 has a negative control strong enough
  to say "the information was not used". H1 and H3 say "no effect detectable at
  this sample size" — for H1, anything below ~0.05 pKd is invisible with n = 107.
* **MD and energy cannot be separated**: every complex with MD also has energies.
* **The GNN never got a fair scale test.** Its MD cohort is 587 training
  complexes; the obvious next step (MISATO, 6.6× more MD) was not downloaded.

## Installation

```bash
git clone <this repository>
cd SED-GNN-PUBLIC

# CPU: data, features, XGBoost, audits, tests, demo
conda env create -f env/environment.yml && conda activate sedgnn
pip install -e .

# GPU: required for GNN training (22× faster than the CPU build)
conda env create -f env/environment-gpu.yml
```

`env/requirements.txt` is the pip equivalent. Check the install without any
licensed data — this runs the whole pipeline on synthetic fixtures:

```bash
python -m sedgnn smoke --config configs/smoke.yaml   # exits 0, ~1 min
pytest                                               # 318 passed, 15 skipped
```

## Usage

```bash
# 0. point at your own PDBbind copy
export SEDGNN_PDBBIND_ROOT=<PDBbind refined-set>
export SEDGNN_PDBBIND_GENERAL_ROOT=<PDBbind general>
export SEDGNN_PDBBIND_INDEX=<INDEX_general_PL_data.2020>

# 1. dataset, then (optionally) attach MD and energies
python -m sedgnn prepare             --config configs/pdbbind_all.yaml
python -m sedgnn attach-energies     --config configs/pdbbind_all.yaml --csv-dir <AI3 BFE_data>
python -m sedgnn attach-trajectories --config configs/pdbbind_all.yaml --traj-dir <AI3 v2> --replica 0,1,2

# 2. split, features
python -m sedgnn split     --config configs/pdbbind_all.yaml --scheme cold_protein
python -m sedgnn featurize --config configs/pdbbind_all.yaml

# 3. models and evaluation
python -m sedgnn train     --config configs/pdbbind_all_r3.yaml     # XGBoost family
python -m sedgnn train-gnn --config configs/pdbbind_all_teachers_b32v2.yaml
python -m sedgnn evaluate  --config configs/pdbbind_all_r3.yaml --repool

# 4. the verdicts, with controls and multiple-comparison correction
python scripts/distill_verdicts_fdr.py --registry artifacts/splits/pdbbind_all_registry.parquet
python scripts/seed_spread.py ...        # see docs/REPRODUCE.md

# 5. one complex, from files
python -m sedgnn predict --config configs/pdbbind_all_r3.yaml --model <fitted.joblib> --systems <id>
```

Interactive demo (Streamlit, Korean UI, needs a trained model):

```bash
conda env create -f env/environment-demo.yml && conda activate sedgnn_demo
streamlit run demo/app.py --server.address 127.0.0.1
```

Step-by-step with expected runtimes: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Repository Structure

```
src/sedgnn/           pipeline package
  data/               adapters, joins, clustering, splits, leakage checks
  features/           geometry · ligand · protein · md · energy · fusion · graphs
  models/             XGBoost baselines · GNN · frame GNN · teacher/student
  training/           tabular, GNN, distillation, losses
  evaluation/         metrics, cluster bootstrap, pooling, reports
  serving/            single-complex prediction (same code path as training)
scripts/              experiments, audits, judgement and release gates (48)
configs/              one YAML per run (13)
tests/                unit + integration (333 tests)
demo/                 Streamlit app
results/
  figures/            14 figures, used here and in docs/RESULTS.md
  tables/             their source data, aggregates only
  evidence/           verdict tables: deltas, CIs, BH-adjusted p-values
  splits/             fold sizes and the split hash (membership withheld)
docs/                 English: RESULTS · REPRODUCE · DATA · LIMITATIONS
  ko/                 Korean working record and specification (the audit trail)
tools/                release builder, results export, release verifier
```

## Data Availability

**No dataset file is included, no individual experimental affinity in any form,
and no list of PDBbind entries.** PDBbind and CASF-2016 require registration,
and the licence agreement published on the PDBbind+ platform (Art. 2.4) confines
not only the raw data but **derived data** to internal use:

> "You may generate derivative data based on the raw data obtained from
> PDBbind+, but these derivative data are limited to internal use only by
> yourself and members of your organization at the same site."

Two rules follow, and the gate enforces both:

* **A measurement stays a measurement without its identifier.** Hashing
  `system_id` and keeping the value column is not anonymisation of anything that
  matters, so the values were removed — including the 107-point
  observed-versus-predicted scatter plot that an earlier draft of this release
  carried.
* **A membership list is derived data.** Which entries carry a usable uncensored
  pKd is PDBbind's curation, so the fold manifests were removed too (sixteen
  files; `docs/DATA.md` names them). What replaces them is
  `results/splits/split_manifest_summary.json`: fold sizes, achieved fractions
  and the **`split_hash`**, which is computed over the member lists — so a
  reader who regenerates a split from their own licensed copy can confirm it is
  the same one without this repository naming a single entry.

Published instead: aggregate metrics, the verdict tables, and the figures built
from them. Reporting aggregate findings from a licensed database is a judgement
about scope, not a permission this project holds; it is stated as such in
[`NOTICE.md`](NOTICE.md). AI3/PLAS is freely downloadable and is cited there as
its licence requires.

The release gate is in the repository and anyone can run it:

```bash
python tools/verify_release.py        # exit 1 if anything restricted is present
```

Details and exactly how to regenerate what is missing: [`docs/DATA.md`](docs/DATA.md).

## References

* Liu et al., *PDBbind*: <https://www.pdbbind-plus.org.cn/>
* Su et al., CASF-2016 scoring-power benchmark, *J. Chem. Inf. Model.* 59, 895 (2019)
* AI3 / PLAS dataset — required citations in [`NOTICE.md`](NOTICE.md):
  <https://doi.org/10.1038/s41597-022-01631-9> ·
  <https://doi.org/10.1038/s41597-023-02872-y> ·
  <https://www.devalab.in/AI3/licenses/>
* Siebenmorgen et al., *MISATO* (considered, not used): <https://doi.org/10.1038/s43588-024-00627-2>
* Benjamini & Hochberg, *J. R. Stat. Soc. B* 57, 289 (1995) — the FDR control used throughout
* Vapnik & Izmailov, learning using privileged information, *JMLR* 16, 2023 (2015) — the teacher/student setup

## AI-assisted Development

This project was built by one person working with Claude (Anthropic) as a coding
assistant.

What the author did: chose the question and the three hypotheses, decided the
split design and the curation rules, wrote the pass/fail criteria before the runs,
decided what counted as a negative control, read the results and decided which
conclusions to withdraw, and decided what this repository publishes.

What the assistant did: wrote and refactored the package, the scripts, the tests
and the documentation drafts; ran the pipeline, the experiments and the audits as
instructed; and produced the figures and tables from the run outputs. GNN
training ran on a rented GPU.

Reviewing the assistant's output was part of the work rather than a formality:
the audit trail in `docs/ko/` records defects found in produced code and in
produced numbers, including a wrong FDR threshold that had inflated the count of
significant results, and nine places where a document's prose disagreed with the
data file beside it.

Two practices made this workable and are visible in the repository:

1. **Pass criteria were written before results.** `docs/ko/08_phase2_preregistration.md`
   and `docs/ko/13_gpu_retrain_preregistration.md` were frozen in advance; both
   runs then recorded outcomes that went against the project's own hypothesis.
2. **Nothing is trusted because it was produced; it is trusted because it was
   checked.** Verdict scripts live in the repository rather than in scratch
   files (three defects had been hiding in a scratch script), gates return a
   non-zero exit code, and the checkers were themselves tested against a
   deliberately failing input first.

The Korean development record under [`docs/ko/`](docs/ko/) is the unedited
version of that process, including the conclusions that were later withdrawn.
Code comments are in Korean; all documentation outside `docs/ko/` is English.

---

MIT licensed ([`LICENSE`](LICENSE)) for the code, documentation and aggregate
tables. Third-party data terms: [`NOTICE.md`](NOTICE.md).
Release audit: [`PUBLIC_RELEASE_REPORT.md`](PUBLIC_RELEASE_REPORT.md).
