# Reproducing this project

Three levels, in increasing order of what you need:

| Level | Needs | Time |
|---|---|---|
| A. Figures and tables | this repository only | seconds |
| B. Code correctness | this repository only | ~1 minute |
| C. The numbers themselves | your own PDBbind + CASF-2016, optionally AI3 | hours to days |

---

## A. Regenerate every figure from the published tables

```bash
python tools/make_figures.py
```

Reads `results/tables/*.csv` and rewrites `results/figures/*.png`. No licensed
data involved: the published tables are aggregates, which is also why the
figures in the README can be checked against their own source numbers.

## B. Check the code without any dataset

```bash
pytest                                              # 318 passed, 15 skipped
python -m sedgnn smoke --config configs/smoke.yaml  # whole pipeline, synthetic
```

The smoke command generates synthetic complexes from a seed, then runs prepare →
split → featurize → train → evaluate end to end and prints a summary. It is a
plumbing check: the scores it prints mean nothing.

The 15 skips are honest skips, not silent passes:

| Skipped | Needs |
|---|---|
| 1 GNN test | a CUDA device |
| 1 prefilter test | the licensed PDBbind copy |
| 7 serving tests | a trained model plus stored benchmark predictions |
| 6 serving-gate tests | the same, plus specific PDBbind structures |

The last two groups verify that the serving path reproduces the benchmark
predictions exactly and that it refuses the input types training discarded.
They run as soon as you have completed level C.

## C. Rerun the pipeline on real data

### What you must obtain yourself

| Data | Where | Needed for |
|---|---|---|
| PDBbind v2020 general + refined + index | <https://www.pdbbind-plus.org.cn/> (registration) | everything |
| CASF-2016 core set | ships with PDBbind | the external fold |
| AI3 / PLAS V2 energies (`BFE_data`, ~118 MB) | `aws s3 cp --no-sign-request s3://ai3data/version2/BFE_data/ . --recursive` | the energy block |
| AI3 / PLAS V2 trajectories (~78 MiB per complex) | same bucket, per complex | the MD block |

MD and energy are optional: `static_ligand`, the deployed model, needs neither.

```bash
export SEDGNN_PDBBIND_ROOT=<PDBbind refined-set>
export SEDGNN_PDBBIND_GENERAL_ROOT=<PDBbind general>
export SEDGNN_PDBBIND_INDEX=<INDEX_general_PL_data.2020>
export SEDGNN_CASF_CORESET=<CASF-2016 .../power_scoring/CoreSet.dat>
```

### The run

```bash
conda activate sedgnn

# 1. dataset: parse, curate, record every exclusion with its reason
python -m sedgnn prepare --config configs/pdbbind_all.yaml          # ~20 min

# 2. optional blocks
python -m sedgnn attach-energies     --config configs/pdbbind_all.yaml --csv-dir <BFE_data>
python -m sedgnn attach-trajectories --config configs/pdbbind_all.yaml \
       --traj-dir <AI3 v2 trajectories> --replica 0,1,2

# 3. clustering and splits (BLAST prefilter + alignment; the slow stage)
python -m sedgnn split --config configs/pdbbind_all.yaml --schemes cold_protein

# 4. features (8 workers; the MD blocks dominate when present)
python -m sedgnn featurize --config configs/pdbbind_all.yaml
python -m sedgnn build-dynamic-nodes --config configs/pdbbind_all.yaml

# 5. models
python -m sedgnn train --config configs/pdbbind_all_r3.yaml         # XGBoost family
conda activate sedgnn_gpu
python -m sedgnn train-gnn --config configs/pdbbind_all_teachers_b32v2.yaml
python -m sedgnn distill   --config configs/pdbbind_all_teachers_b32v2.yaml

# 6. evaluation and verdicts
conda activate sedgnn
python -m sedgnn evaluate --config configs/pdbbind_all_r3.yaml --repool
python scripts/distill_verdicts_fdr.py \
       --registry artifacts/splits/pdbbind_all_registry.parquet
python scripts/seed_spread.py --help      # per-seed vs prediction-average verdicts
python scripts/score_teachers_rerun.py --help
```

### Measured costs on the hardware used

| Stage | Cost |
|---|---|
| `prepare` on 19,443 records | ~20 min, 8 workers |
| `split` (clustering + alignments) | hours; the alignment cache dominates |
| `featurize`, tabular only | minutes |
| `featurize` with MD, 2,581 complexes | 2.8 GB of features, ~30 s with 8 workers |
| Frame graphs, 15,480 graphs | 974 s, 6.1 GB |
| One GNN epoch (2,410 systems) | **18.6 s** on RTX 4060 Ti / 4090; **417 s** on a CPU torch build |
| 3-seed teacher re-run (45 fits) | 3.5 h on three rented RTX 4090s (~USD 8) |
| AI3 trajectory download, one replica | 48.9 GiB transferred, 9.0 GiB stored, 73 min |

### Two traps that cost real time here

* **A CPU torch build in the GPU environment looks identical and is 22× slower.**
  Check `torch.version.cuda is not None`, not `nvidia-smi`.
* **`pytest -q` hides the pass count**, because `addopts` in `pyproject.toml`
  already contains `-q` and the second one suppresses the summary line. Run
  plain `pytest`.

## What will not reproduce exactly

| | |
|---|---|
| Tabular models | deterministic at a fixed seed; the published tables were produced this way |
| GNN training | bit-identical across processes at the same seed **on the same machine**; across machines the measured drift was up to 0.051 MAE, which is enough to flip the binary "did it learn" check but not the rankings |
| Splits | deterministic given the same registry and seed. Membership is not published (see `DATA.md`); `results/splits/split_manifest_summary.json` carries each scheme's `split_hash`, so a split you regenerate can be checked against the one used here |
| Figures | deterministic from the published tables |

## Regenerating what the public copy does not carry

The release excludes model weights, feature matrices and every table holding
individual experimental labels. To rebuild them, complete level C; the file
names are listed in `results/BUILD_MANIFEST.csv` with the reason each one was
left out.
