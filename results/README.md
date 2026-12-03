# results/

Everything published from the runs. Aggregates only — see
[`../docs/DATA.md`](../docs/DATA.md) for what was removed and why.

| Folder | What it holds |
|---|---|
| `figures/` | the 14 PNGs used in the README and `docs/RESULTS.md` |
| `tables/` | their source data; `tools/make_figures.py` reads nothing else |
| `evidence/` | the verdict tables the claims rest on, one folder per run date |
| `splits/` | fold sizes, achieved fractions and the split hash. Membership is **not** published — see [`../docs/DATA.md`](../docs/DATA.md) |
| `BUILD_MANIFEST.csv` | every file of the private repository, the decision taken, and the reason |

## Which file backs which claim

| Claim in the README | Evidence |
|---|---|
| every GNN loses to the XGBoost baseline | `evidence/20261201_teachers_b32v2/verdicts_vs_static_ligand.csv` (external), `..._test/` (test), per-seed variants beside them |
| the constant-prediction failure is gone after the fix | `evidence/20261201_teachers_b32v2/learning_check_new.csv`, `training_health.csv` |
| MD and energy effects sit inside the seed band | `tables/06_md_effect.csv`, `tables/07_energy_effect.csv`, `evidence/20261130_gnn/3seed/seed_spread.csv` |
| shuffled energies score like real ones | `evidence/20261130_phase3/verdicts_predavg.csv`, `lambda_sweep.csv` |
| BH-FDR cut 6 significant results to 2 | `evidence/20261129_distill/distill_verdicts_fdr.csv`, `evidence/20261130_final_audit/distill_verdicts_recomputed.csv` |
| external has no near neighbour in train (max identity 0.440) | `evidence/20261130_phase1/external_identity_summary.json`, and the positive control `external_identity_summary_query_train.json` |
| val leaks: 10 external complexes at identity ≥0.9 | same two files, `per_fold[val]`: `ge_0_90` = 10, `eq_1_00` = 1 |
| the split choice is worth 0.181 pKd | `tables/14_split_effect.csv`, `evidence/20261130_phase4/time2014_external.csv` |
| a strict split is not constructible (98.2% one component) | `evidence/20261201_strict/strict_cluster_report.json`, `split_comparison.csv` |
| which evidence was withheld, and why | `BUILD_MANIFEST.csv`, rows whose reason starts "enumerates" |
| the margin decomposition is seed-unstable | `evidence/20261201_items45/margin_decomposition_by_control_seed.csv` |
| more data did not help the GNN | `tables/15_data_ladder.csv`, `evidence/20261201_ladder/ladder_verdicts.csv` |
| machine drift can flip the learning check | `evidence/20261201_cross_machine/paired.csv`, `per_seed.csv` |
| documented numbers match the run outputs | `evidence/20261130_phase1/report_number_check.csv` — **the file is empty on purpose**: it holds one row per mismatching line, and there were none |
| the pocket-cut approximation costs 0.037 median | `evidence/20261201_serving/pocket_cut_summary.json` |

These are raw run outputs, so some column headers are Korean: `학습성립` =
learning check passed, `차이` = delta, `판정` = verdict, `시드폭` = seed spread,
`실행` = run, `군집` = clusters, `단` = rung. The tables under `tables/` are the
same numbers with English headers.

Folder names are run dates: `20261129` through `20261201`. Where a folder holds
both an original and a `_remote` or `_fix1` variant, the suffixed one is the
later re-run; `docs/ko/14_gpu_retrain_results.md` is the authority on which run
a published number comes from.

## Regenerating

```bash
python tools/make_figures.py                       # figures from tables/
python tools/export_results_tables.py --source <private repo>   # tables/
```

The second command needs the working copy with the licensed data; it is included
so that the derivation of each published aggregate is inspectable, in particular
the two tables that were reduced rather than copied (`08_*`, `12_*`).

Sixteen files that the earlier draft of this release carried were removed before
publication: each one listed PDBbind entries row by row (fold membership, nearest
neighbour pairs, cluster ids), which is data derived from PDBbind rather than a
summary of it. `BUILD_MANIFEST.csv` names every one, with the count of entries
it held. The claims they supported are all still backed by the aggregate files
above.
