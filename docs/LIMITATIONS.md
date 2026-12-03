# Limitations

Condensed from the full Korean list ([`ko/LIMITATIONS.md`](ko/LIMITATIONS.md),
which also carries the per-run detail). Nothing here is hypothetical: each item
is something that was measured, or something that was deliberately not measured.

## 1. What the model may not be used for

* **Any decision about a real compound.** External MAE 1.237 pKd is roughly a
  seventeen-fold error in affinity. It narrows a ranking; it does not estimate a
  measurement.
* **Anything outside its chemistry.** Trained on crystallised, non-covalent
  complexes with a bound pose. Covalent binders were removed by construction
  (94.4% of all exclusions), metalloprotein coverage was never audited, and no
  pose-generation step exists: a wrong input pose produces a confident number.
* **Comparison with published CASF scores.** Those models train on the 9,139
  systems this split discards. The numbers are not on the same scale.

## 2. Where the performance actually sits

| | |
|---|---|
| Deployed model, external | 1.237 pKd |
| Train-median floor, same fold | 1.565 pKd |
| Margin | **0.329 pKd**, of which about half is attributable to similarity between training and evaluation complexes |
| On a stricter split | **+0.084 pKd** [+0.015, +0.160] survives |

So the model is better than guessing the median, and the honest size of "better"
depends on how strict the split is — which is itself the project's largest
measured effect (0.181 pKd between two splits of the same data).

## 3. Statistical power is the binding constraint

* The external fold is **107 complexes**. Seed-to-seed spread of the GNNs is
  0.066 (median) to 0.208 (max) MAE, while the effects under test were ≤0.058.
  The instrument is coarser than the thing being measured.
* **"Not confirmed" is not "disproved."** Only H2 (energy) has a negative
  control at all: shuffling the energy values across complexes does not make the
  model measurably worse, which is evidence of *no detectable use of the real
  values* — weaker than "the block was not used", since the shuffled arm keeps
  the block's distribution and its availability flags. H1 and H3 mean "no effect
  detectable here". For H1 the explicit bound is: anything below
  ~0.05 pKd cannot be seen with n = 107.
* Before BH-FDR correction, 6 comparisons looked significant; after it, 2. Any
  uncorrected table in an earlier draft of this work was wrong.

## 4. The MD axis — the weakest part of the design

* **Coverage.** Only 2,581 complexes have MD, which becomes 587 training
  complexes in the cohort used for the frame models. At that size the GNN did
  not train at all until the optimisation was fixed, and the fix did not improve
  accuracy.
* **MD and energy cannot be separated.** Every complex with a trajectory also
  has energies (100%), so no experiment in this repository isolates one from the
  other.
* **The frame-count effect is confounded.** Six frames per complex is also six
  times as many training graphs; the control that shuffles frames was not run.
* **Not usable in practice even if it worked.** Features require a bound-state
  trajectory for the complex of interest, which costs far more than the
  prediction is worth.

## 5. The energy axis

* Shuffled energies score like real energies (−0.0008 MAE), so the block was not
  used. This is the project's one strong negative statement.
* Using energies as an auxiliary **target** was actively harmful: the main head
  collapsed to a constant (prediction-sd ratio 0.073 → 0.000 across three
  seeds). Multi-task learning was not harmless here.
* The central Phase 3 question — is any benefit information or just
  regularisation? — **cannot be answered**, because the comparison baseline
  (`shuffled`) failed the learning check. The experiment designed to answer it
  does not support an answer.

## 6. Leakage paths that remain

* **`val` is contaminated with respect to `external`.** 10 external complexes
  have a ≥0.9 identity neighbour in `val`, one at identity 1.000. `val` drove
  early stopping and model selection, so a selection-level leak exists. Cleaning
  it changed the score by −0.0007 [−0.0063, +0.0053] — indistinguishable — but
  the path is still open.
* **The internal test fold is not clean**: 159 ligand matches at Tanimoto 1.0
  and 46 proteins at identity ≥0.9 with training. It is reported as exploratory
  everywhere in this repository.
* **A truly strict split is not constructible here.** Under single-linkage at
  the strict criterion, 98.2% of all systems fall into one connected component.
  Evaluation-side-only strictness leaves 411 training systems.

## 7. Reproducibility defects, not hidden

* **Machine drift flips a binary gate.** The same settings and seeds on a local
  RTX 4060 Ti (torch 2.6.0) and a rented RTX 4090 (torch 2.8.0) gave paired
  differences that were indistinguishable in all three folds (max |per-seed
  difference| 0.051), **but** the yes/no "did it learn" check disagreed for one
  variant (3 seeds pass locally, 2 fail remotely). Any citation of that gate has
  to name the machine.
* **Batch-size reporting is fold-specific.** "Raising the effective batch fixed
  the collapse" holds on `test`; on `external` several variants still fail.
* **The older distillation run cannot pass the current gate** and its results
  are kept only as a superseded record.
* The first remote attempt was discarded entirely (a race condition between
  concurrent jobs deleted symlinks) and quarantined rather than reused.

## 8. Comparisons that are not valid

Do not place these side by side:

| | |
|---|---|
| `test` MAE and `external` MAE | different contamination levels |
| this project's CASF numbers and published CASF numbers | different training pools |
| `cold_protein` scores and `time2014` scores | 0.181 pKd of split effect |
| per-seed verdicts and prediction-average verdicts | different estimators; both are reported for this reason |
| run-to-run differences under a fixed seed | measured as noise up to 0.35 MAE in the memorisation diagnostic |

## 9. How to read this project

It is a negative result with the controls needed to make it a result rather than
an absence: the designed model loses to the simplest baseline, the reason is
measured rather than assumed, and the two moments where the project's own
conclusions were wrong are recorded in the same documents as the conclusions.

The strongest finding is not a model. It is that one preprocessing decision
moved the external score by 0.181 pKd while every modelling effect stayed under
0.06.
