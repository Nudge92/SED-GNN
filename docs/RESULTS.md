# Results

Every number here is read from `results/tables/`, which is generated from the
run outputs. Figures referenced by name are in `results/figures/`.

Two folds are reported throughout:

* **`external_test` (n = 107)** — CASF-2016 core, uncensored pKd only. No
  complex in it shares a protein cluster or ligand cluster with training. This
  is the only fold quoted as a result.
* **`test` (n = 757)** — held out, but 159 complexes share a ligand at Tanimoto
  1.0 with training and 46 share a protein at identity ≥0.9. Exploratory.

---

## 1. Scoreboard

`results/tables/05_model_scores.csv` · figure `05_model_scores.png`

| Model | external MAE | 95% CI | seed spread | test MAE |
|---|---|---|---|---|
| `tuned_static` | 1.218 | [1.034, 1.427] | 0.081 | 1.077 |
| **`static_ligand`** (deployed) | **1.237** | [1.051, 1.448] | **0.036** | 1.095 |
| `static_ligand` + MD | 1.246 | [1.054, 1.460] | 0.039 | 1.088 |
| `full_tabular` (455 cols) | 1.256 | [1.064, 1.475] | 0.038 | 1.098 |
| `static_ligand` + energy | 1.271 | [1.084, 1.485] | 0.033 | 1.097 |
| `teacher_sed` (GNN, the designed model) | 1.385 | [1.161, 1.646] | 0.051 | 1.243 |
| `teacher_dynamic` (GNN) | 1.427 | [1.212, 1.672] | 0.208 | 1.237 |
| `train_median` (floor) | 1.565 | [1.342, 1.825] | 0 | 1.272 |

The CIs overlap heavily. The ranking is readable; most individual gaps are not.
That is why the deployment choice was made on seed stability and input width
rather than on the first decimal place.

### Why `static_ligand` and not the top row

| Criterion | `tuned_static` | `static_ligand` |
|---|---|---|
| external MAE | 1.218 | 1.237 (−0.019, inside a 0.081 seed spread) |
| seed spread | 0.081 | **0.036** |
| inputs needed | same | same, and never MD (14% coverage) or energy (39.8%) |
| serving = benchmark | not checked | **max difference 0.00e+00 over 25 complexes** |
| selection route | best of 320 val fits — and the single-seed val winner lost on all three folds when retrained | fixed hyper-parameters |

## 2. The three hypotheses

### H1 — MD ensemble summaries

`06_md_effect.csv` · figure `06_md_and_energy_effect.png`

| Fold | ΔMAE (+ = worse) | seed spread, baseline / augmented |
|---|---|---|
| test | −0.007 | 0.017 / 0.014 |
| external | +0.009 | 0.036 / 0.039 |

16 of 16 paired comparisons were indistinguishable after BH-FDR (closest
p_BH = 0.057). A later run filled the 105 `between_replica_std` columns that had
been entirely missing (107 → 212 usable MD columns); the control confirmed the
only change was those columns (models that do not read them: max prediction
difference 0.00000), and the verdict did not move.

**Final statement:** not "MD does not help", but *"if an effect exists it is
below 0.05 pKd, and n = 107 cannot detect it."*

### H2 — computed energy components

`07_energy_effect.csv`

| Comparison | fold | ΔMAE |
|---|---|---|
| + energy | test / external | +0.002 / +0.035 |
| + energy, **shuffled across complexes** | test / external | −0.001 / +0.018 |

The negative control is the result: shuffled energies score like real ones, so
the block carried no usable signal into the fit. The Phase 3 auxiliary-loss
version was worse than that in the pre-fix run — the auxiliary task collapsed the
main head to a constant (prediction sd 0.073 → 0.000; as a fraction of the label
sd, 0.040 → 0.000). After the optimisation fix that variant does train (ratio
0.15–0.22) and still shows no benefit, so the collapse is a fact about the first
run, not about auxiliary losses in general.

### H3 — the two sources together, and atom-level resolution

The specification states H3 as *"integrating both sources beats adding either
alone"* (`ko/specs/EXPERIMENTS.md` §1); the final reports restate it as
*"atom-level MD resolution beats system-level summaries"*. Both were tested,
neither was confirmed, and the repository is inconsistent about which one it
calls H3 — so both are reported here.

**Integration.** `teacher_sed` (graph + dynamics + energy) does not beat
`teacher_dynamic` or `teacher_static`, and all three lose to the tabular
baseline by 0.16 to 0.24 pKd on external (§3).

**Atom-level resolution.** Not confirmed, BH-adjusted p = 0.81. The related measurement is more useful than
the verdict: PDBbind and AI3 atom orders agree for **24 of 2,535** complexes
(0.9%), so the atom-level join had to be solved by graph isomorphism plus
internal distances. An index-based join would not have raised an error; it would
have attached the wrong atoms silently.

## 3. GNN versus the tabular baseline

`13_gnn_vs_baseline_margins.csv` · figure `11_gnn_vs_baseline_margins.png`

Margins are paired per-complex differences against `static_ligand`; positive
means the graph model is worse.

| Model | external, before fix | external, after fix | p_BH (after) |
|---|---|---|---|
| `teacher_static` | +0.235 | +0.228 | 0.000 |
| `teacher_dynamic` | +0.190 | +0.156 | 0.004 |
| **`teacher_sed`** | +0.149 (CI only) | **+0.241** | **0.0008** |
| `teacher_sed_SHUFFLED` | +0.190 | +0.304 | 0.000 |

"The fix" = early stopping added, epoch cap 40 → 150, three seeds, run on rented
RTX 4090s. It removed the constant-prediction failure in the teacher runs
(11 of 60 model × fold × seed evaluations → 0 of 36; the denominators differ
because the old run covered 6 models over 4 folds and the retrain 4 over 3, and
all 11 failures were seed 2) and left every ranking unchanged. Phase 2/3 are a
separate set of runs and 3 of their 8 variants still fail the check on
`external_test` (§4). The one ambiguous verdict before the fix
(`teacher_sed`, split decision, p_BH 0.055) resolved **against** the project's
own hypothesis.

## 4. The learning check that changed the conclusions

`11_gnn_learning_check.csv`, `17_step_control.csv` · figures `09`, `10`

![GNN training curve](../results/figures/09_gnn_training_curve.png)

Registered in advance: a fit counts as having learned only if the standard
deviation of its predictions is at least 10% of the label standard deviation.

| Phase | Variants passing |
|---|---|
| Phase 2 (static / MD summary / 1 frame / 6 frames) | 1 of 4 |
| Phase 3 (off / no-extra / auxiliary on / shuffled) | 0 of 4 |

Without that check, seven near-constant predictors would have been compared by
MAE and reported as "no difference between the inputs". The honest conclusion
was instead: *at a 587-complex cohort this GNN does not train*.

The cause was then isolated by asking the same code to memorise 20 and 50
complexes with no validation set:

| n | batch | steps | final MAE |
|---|---|---|---|
| 50 | 4 | 3,900 | 1.475 |
| 50 | 32 | 600 | 0.351 |
| 50 | 32 (step-controlled, 300 epochs) | 600 | **0.084** |

Fewer, larger steps; far lower error. Gradients, masks and wiring were checked
separately and were healthy (58 of 58 parameter tensors updating after one
step). It was an optimisation failure, not a bug.

A second finding from the same panel: two runs with identical settings and the
same seed produced 0.872 and 0.523. Any single-run claim in this regime would
have been noise.

## 5. Effects that were larger than the models

### Split construction: 0.181 pKd

`14_split_effect.csv` · figure `12_split_effect.png`

| Split | external systems whose protein cluster also appears in train | `static_ligand` external MAE |
|---|---|---|
| `cold_protein` | 0 / 285 (0%) | 1.237 |
| `time2014` | 237 / 285 (83.2%), across 40 shared clusters | 1.056 |

(`evidence/20261130_phase4/time_split_audit.json`. The Korean report states this
row as 285/285; the published audit file says 237, and the file is what is
quoted here.)

A control that uses no features at all — `train_median`, which predicts the
median of the training labels, so it is feature-free rather than label-free —
moves by 0.003, which rules out a label-distribution explanation. It does not
rule out training-pool size: that comparison is not size-matched, and the
decomposition below is the one that separates the two. No input block moved the score by more than 0.06; architecture did
move further, in the losing direction (§3).

### How much of the margin over the floor survives a stricter split

The model beats the train-median floor by 0.329 pKd on external. Decomposed
against size-matched random controls over three seeds:

| Component | Share |
|---|---|
| training-set size | 23% (range 16–35%) |
| similarity between training and evaluation complexes | 51% (range 40–58%) |
| what remains | 26% |

The decomposition is unstable across seeds — the control margin's own seed
spread (0.061) is about the size of the size component — so the only sentence
that survives is: **on a split that filters out similar training systems, a
margin of +0.084 pKd [+0.015, +0.160] remains.** Three causal claims made
earlier about this decomposition were withdrawn.

### More data did not fix the GNN

`15_data_ladder.csv` · figure `13_data_ladder.png`

![Data ladder](../results/figures/13_data_ladder.png)

602 → 1,205 → 2,410 training complexes. Of 21 comparisons, one survived BH-FDR,
and its direction was *more data, worse score*. |ΔMAE| ÷ seed spread ranged 0.04
to 0.41, so this ladder cannot detect an effect of the size being looked for —
it is not evidence that scale would not help.

## 6. Feature importance

`09_feature_importance.csv` · figure `08_feature_importance.png`, for
`full_tabular`:

| Block | gain share | SHAP share | permutation ΔMAE |
|---|---|---|---|
| ECFP4 | 0.63 | 0.27 | +0.032 |
| static interface (`st_`) | 0.06 | 0.42 | **+0.173** |
| ligand descriptors (`lig_`) | 0.02 | 0.17 | +0.069 |
| computed energy (`en_`) | 0.17 | 0.08 | +0.006 |
| MD summary (`md_`) | 0.11 | 0.06 | **−0.000** |

Gain and SHAP answer "did the model use this?"; permutation answers "does
breaking it cost anything?". The gap between them is what H1 and H2 come down
to: the MD and energy blocks are read by the model, and removing either costs
nothing measurable. Redundancy with the interface-geometry block is the reading
consistent with these numbers — that block carries the largest share on both
metrics — but it was not tested directly here, so it is a hypothesis, not a
result.

## 7. What the deployed model is like to use

`08_error_summary.csv` · figure `07_error_distribution.png`

| Fold | n | MAE | RMSE | Pearson r | within 1 log | within 2 log |
|---|---|---|---|---|---|---|
| external_test | 107 | 1.237 | 1.517 | 0.658 | 48% | 80% |
| test | 757 | 1.095 | 1.388 | 0.513 | 55% | 85% |

![Similarity vs error](../results/figures/14_similarity_vs_error.png)

Error against similarity to the training proteins: the highest identity any of
the 107 external complexes reaches against a training protein is 0.440, and the
three bins hold 39 / 53 / 15 systems — too few to claim a trend.

Serving matches the benchmark exactly when given a pocket file. Given a whole
protein instead, the pocket is cut at 8 Å, which moves the prediction by a
median of 0.037 and at most 0.406 pKd (25 complexes measured).

## 8. Conclusions withdrawn during the project

Kept here because they are the part of the record that is hardest to fake.

| Claim | Became |
|---|---|
| "MD is significant on the external fold" (p_BH 0.037) | p_BH 0.053 — a defect in the verdict script had mis-set the FDR threshold |
| "6 results are significant" | 2. The first run's BH step used a wrong threshold; with 8 of 20 comparisons at raw p < 0.05, a correct BH-FDR leaves 2 |
| "distillation works" (ΔMAE −0.201) | the most extreme of three seeds; prediction-average effect −0.058, one seed reversed |
| "GPU GNN training is non-deterministic" | measured: bit-identical across processes at the same seed. The claim had been carried over from a different project |
| "58% of the margin is similarity" | a single-seed value of a quantity whose seed range is 40–58%; three causal claims withdrawn |
| Phase 2/3 input comparisons | relabelled: those were comparisons between models that had not converged, then re-run |

Full Korean record, including the audit that found these:
[`ko/FINAL_AUDIT.md`](ko/FINAL_AUDIT.md), [`ko/14_gpu_retrain_results.md`](ko/14_gpu_retrain_results.md).
