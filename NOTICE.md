# Third-party data and software

This repository contains **no dataset files**. It contains code, documentation,
and aggregate result tables. Everything below describes data you must obtain
yourself, under its own terms, before any pipeline stage will run.

## Datasets used

| Dataset | Used as | Obtained from | Redistribution |
|---|---|---|---|
| **PDBbind v2020** (general + refined) | crystal structures, experimental pKd labels, split index | <https://www.pdbbind-plus.org.cn/> — registration required | **Not permitted, for raw and for derived data alike** (Art. 2.4, quoted below). No structure file, no individual measured affinity, and no per-entry list is published here. |
| **CASF-2016 core set** | the external evaluation fold (107 uncensored pKd entries of 285) | distributed with PDBbind | **Treated as not permitted**, same as above. |
| **AI3 / PLAS version 2** | MD trajectories (frames, contacts, pose RMSD) and MM-PBSA energy components, used as **features only** | `s3://ai3data`, <https://registry.opendata.aws/ai3/> | Permitted by AI3 License v1.0 §3 with attribution; not redistributed here regardless, because the files are large and are not needed to read the results. |
| **MISATO** | considered and **not downloaded** (132.8 GB single file, no energy components) | <https://zenodo.org/record/7711953> | CC BY 4.0 per the Zenodo record. |

### AI3 attribution and citation (required by AI3 License v1.0 §3 and §9)

Copyright (2025) U. Deva Priyakumar. Curated by IIIT Hyderabad.
Accessed 2026-11-29 from <https://registry.opendata.aws/ai3/>.

Citations required by §9:

* <https://doi.org/10.1038/s41597-022-01631-9>
* <https://doi.org/10.1038/s41597-023-02872-y>
* <https://www.devalab.in/AI3/licenses/>

The AI3 licence text calls its contents **synthetic data**: the affinities in
that dataset are MM-PBSA calculations, not measurements. This project therefore
uses AI3 only on the input side. Every label it trains against is an
experimental PDBbind value.

### What "treated as not permitted" means in practice

* no raw structures, trajectories, indices or feature matrices in this repository;
* **no individual experimental binding affinity, in any form** — not as a table
  column, not under a hashed identifier, not as a row of points in a figure.
  Hiding which complex a measurement belongs to does not make the measurement
  redistributable, so the release gate counts a bare value column as a
  violation too (`tools/verify_release.py`, check 4);
* aggregates are published: counts, means, MAE, RMSE, confidence intervals,
  correlations, per-bin summaries;
* **no per-entry list either.** The licence agreement published on the PDBbind+
  platform, Article 2.4, is explicit that the restriction follows the derivation:

  > "You may generate derivative data based on the raw data obtained from
  > PDBbind+, but these derivative data are limited to internal use only by
  > yourself and members of your organization at the same site. Without specific
  > written authorization from Fudan University and TopScience, you also may not,
  > in any way, re-distribute, disseminate, lend, or transfer the derivative data
  > you generate to third parties."

  A fold-membership list is derivative data in that sense, so the split manifests
  were removed and replaced by `results/splits/split_manifest_summary.json` —
  fold sizes, achieved fractions and the `split_hash`, which lets a reader verify
  a split they regenerate from their own copy without this repository naming an
  entry. The gate enforces the rule by counting identifiers
  (`tools/verify_release.py`, check 4b). `docs/DATA.md` lists the sixteen files
  this removed.

### What is published is the research finding, not the data

Aggregate metrics, deltas, confidence intervals and figures are reported here in
the way any study citing PDBbind reports them. That is a judgement about scope,
not a permission granted by Art. 2.4, which contains no carve-out for summary
statistics; it is recorded here so a reader can disagree with it. The author
sought no written authorization from the rights holders, and this repository
should not be read as having one.

## Scope of the MIT licence

[`LICENSE`](LICENSE) is the unmodified MIT text, so that GitHub and automated
licence scanners identify it correctly. Its grant covers the **code,
documentation and aggregate result tables in this repository only**. It does
not, and cannot, cover the third-party datasets the code was run on: those are
not redistributed here, and their terms are the ones set out above.

## Third-party software

The code here is MIT licensed and vendors no third-party source. It imports:

| Package | Licence |
|---|---|
| NumPy, pandas, SciPy, scikit-learn, PyArrow, PyYAML, matplotlib | BSD-3-Clause / BSD-style |
| RDKit | BSD-3-Clause |
| XGBoost | Apache-2.0 |
| PyTorch | BSD-3-Clause |
| Biopython | Biopython License (BSD-style) |
| freesasa (optional) | MIT |
| h5py (optional) | BSD-3-Clause |
| Streamlit (demo only) | Apache-2.0 |
| py3Dmol (demo only) | BSD-3-Clause |
| MDAnalysis (optional, not imported by any module) | LGPL-3.0-or-later |

No GPL-licensed library is imported, so MIT applies to this code without
conflict. MDAnalysis is LGPL and is listed as an optional extra only; the
trajectory reader in `src/sedgnn/data/ai3_traj.py` parses frames directly and
does not import it.
