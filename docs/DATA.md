# Data availability

What is in this repository, what is not, and why.

## Not here

| Not published | Reason |
|---|---|
| PDBbind and CASF-2016 structures, indices, pocket and ligand files | registration-gated; redistribution terms are not met |
| **Individual experimental binding affinities, in any form** | same, and see the label rule below |
| **Any file that lists PDBbind entries row by row** — fold membership, nearest-neighbour pairs, per-entry cluster ids | derived data, and the PDBbind+ licence confines derived data to internal use; see the entry rule below |
| AI3 trajectories, MM-PBSA CSVs | redistribution *is* permitted by AI3 License v1.0 §3, but the files are large and are not needed to read the results; attribution and the required citations are in [`../NOTICE.md`](../NOTICE.md) |
| Feature matrices (`artifacts/features/`, 28 GB) | derived from the above, regenerable |
| Trained model weights | derived from PDBbind labels; no redistribution permission was established, so none are shipped |
| Rented-GPU operation scripts | account handling and SSH procedure; irrelevant to the method |

## The rule used for labels

> Removing the identifier does not make the measurement redistributable.

An early version of this release hashed `system_id` and kept the label column.
That was wrong: the restricted thing is the **measured value**, and a bare
column of values re-attaches to the complexes as soon as row order is known. A
figure plotting 107 observed-versus-predicted points is the same leak drawn with
ink.

So the release gate (`tools/verify_release.py`) fails on:

1. a table with both an identifier column and a label column;
2. a table with a label column and no identifier, past 20 rows;
3. any `.parquet` file at all — every label-bearing table in this project is
   parquet, so the format itself is treated as a blocker;
4. prose in which a PDB-like identifier and a pKd-range number appear on the
   same line.

Two consequences visible in `results/tables/`:

* the observed-versus-predicted table became `08_error_summary.csv` (per-fold
  MAE, RMSE, correlation, error percentiles) and `08_error_histogram.csv` (bin
  edges and counts);
* `12_similarity_vs_error.csv` became per-identity-bin counts and mean/median
  absolute error;
* `03_fold_summary.csv` keeps mean and standard deviation per fold and drops the
  per-fold minimum and maximum, which are single measured values;
* the worked feature example keeps the model's prediction and drops the
  experimental value.

## The rule used for entry lists

The licence agreement published on the PDBbind+ platform, Article 2.4, reads:

> "It should be emphasized that: you may not, in any way, re-distribute,
> disseminate, lend, or transfer the raw data obtained from the PDBbind+ platform
> to third parties. You may generate derivative data based on the raw data
> obtained from PDBbind+, but these derivative data are limited to internal use
> only by yourself and members of your organization at the same site. Without
> specific written authorization from Fudan University and TopScience, you also
> may not, in any way, re-distribute, disseminate, lend, or transfer the
> derivative data you generate to third parties."

A list of which PDBbind entries landed in which fold is derivative data in that
sense: the PDB accession codes are public, but *which entries carry a usable
uncensored pKd* is PDBbind's curation, and the list cannot be built without it.
No written authorization was sought or granted, so sixteen files that an earlier
draft of this release carried were removed:

| Removed | Held |
|---|---|
| `results/splits/pdbbind_all__{cold_protein,time2014,valclean,strict_eval,split_report}.json` | fold membership, 285–18,308 entries each |
| `results/evidence/20261130_phase1/{max_identity,violations}*.csv` (6 files) | nearest-neighbour and identity-violating entry pairs |
| `results/evidence/20261130_final_audit/protein_cross_fold_criterion_pkd_used.csv` | 3,431 cross-fold entry pairs |
| `results/evidence/20261201_strict/systems.csv`, `labels_*.npy` (4 files) | the 4,072-entry list and its cluster ids |

The gate enforces it by **counting**: any text file holding more than 20 distinct
`pdbbind:<code>:<het>` identifiers fails, so a new evidence table cannot slip in
by being written after the rule was. The integer `.npy` arrays hold no identifier
and are listed by name instead — anonymisation is not permission, which is the
same reasoning that removed the measured-value columns.

What this costs: a reader cannot check the exact fold membership. What replaces
it: `results/splits/split_manifest_summary.json` carries each scheme's fold
sizes, achieved fractions, grouping report and **`split_hash`** — the hash is
computed over the member lists, so regenerating a split from your own licensed
copy and comparing hashes verifies it exactly without this repository naming an
entry. Every claim the removed files supported is still backed by an aggregate
that is published; `results/README.md` maps claim to file.

## Here

| Published | What it is |
|---|---|
| `src/`, `scripts/`, `configs/`, `tests/`, `demo/` | the whole pipeline, the audits and the release gates |
| `results/tables/` | aggregates: counts, means, MAE/RMSE, CIs, correlations, per-bin summaries |
| `results/figures/` | regenerated from those tables by `tools/make_figures.py` |
| `results/evidence/` | the verdict tables: paired deltas, bootstrap CIs, permutation and BH-adjusted p-values, seed spread, learning checks |
| `results/splits/` | fold sizes, achieved fractions, grouping report and `split_hash` per scheme — no membership |
| `results/BUILD_MANIFEST.csv` | one row per file of the private repository with the decision taken and the reason |
| `docs/ko/` | the Korean working record, including withdrawn conclusions |

### What is left that mentions an entry at all

Twenty distinct identifiers across the whole repository: a handful quoted in the
Korean record and in this release's own audit report as examples, one worked
feature example (`results/tables/16_feature_example_*`, whose experimental value
is withheld), one data-quality note, and fixtures in `tests/`. Those are
citations, not an extract of PDBbind's curation, and the gate's threshold of 20
per file is set to allow them while failing a list.

## Obtaining the data yourself

| Dataset | Access |
|---|---|
| PDBbind v2020 | <https://www.pdbbind-plus.org.cn/> — register, then download general + refined + plain-text index. Read the licence agreement on that site before redistributing anything derived from it; v2020 was the last freely accessible release, and the platform's current terms are quoted above |
| CASF-2016 | distributed with PDBbind; the external fold uses `power_scoring/CoreSet.dat` |
| AI3 / PLAS V2 | `aws s3 ls --no-sign-request s3://ai3data/` — no account needed. Energies are 118 MB; trajectories are ~78 MiB per complex |
| MISATO | <https://zenodo.org/record/7711953> — CC BY 4.0, 132.8 GB single file. Considered and not used: no energy components, and no per-complex download |

Then follow [`REPRODUCE.md`](REPRODUCE.md) level C.

## Provenance notes worth knowing before you download

* AI3's own licence calls its contents **synthetic data**; its "binding
  affinities" are MM-PBSA calculations. They are used here as features only,
  never as labels.
* The AI3 project page says ~20,000 complexes; the bucket holds 16,000. Counts
  in this repository are measured on the local copies, not quoted from pages.
* CASF ligand SDFs are written in a non-standard V2000 dialect. Reading the same
  molecule from CASF and from PDBbind gives different fingerprints, which
  silently corrupts a leakage audit. Read both sides from one source.
