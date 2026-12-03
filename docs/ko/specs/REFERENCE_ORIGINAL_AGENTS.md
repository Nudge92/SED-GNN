# SED-GNN: autonomous implementation specification

## 0. Mission and operating rules
Build a reproducible Python research framework for protein–small-molecule binding affinity prediction using static structures, bound-state MD ensembles and computed energy descriptors. The final target is experimental pKd; pKi and pIC50 are separate masked tasks. Implement and test, not merely propose code. Work in the current VS Code repository; inspect existing files first, preserve user changes, and never overwrite unrelated files. Keep `PROGRESS.md` with completed tasks, actual commands, test results, blockers and next steps. Continue through all feasible phases without asking routine questions. Never fabricate measurements, dataset schemas, download success or benchmark results. Mark synthetic fixtures explicitly and never mix them with experimental evaluation. Do not buy services, upload private data, accept licenses on the user's behalf, or launch expensive jobs without explicit approval. Default to CPU-compatible smoke tests; use GPU if available and configured. Do not start full dataset downloads or long MD simulations automatically. Report storage, compute and licensing requirements first. If internet or real data are unavailable, finish the executable pipeline with fixtures and record the limitation.

## 1. Scientific hypotheses and scope
H1: dynamic contact distributions improve out-of-distribution affinity prediction over static structure and ligand-only baselines. H2: computed energy descriptors add predictive value beyond size and geometry. H3: a static student distilled from a multimodal teacher improves static-only inference. These are hypotheses, not guaranteed results. Bound-state short MD does not establish equilibrium binding free energy, unbound entropy, or binding kinetics. MM-PBSA is a computed proxy, not experimental ΔG. Do not claim causal or physically unique energy decomposition. Treat the project as noncovalent protein–small molecule binding initially.

## 2. Repository and environment
Use Python 3.11 where compatible; choose pinned compatible versions after checking the actual OS and hardware. Core: NumPy, pandas, scipy, scikit-learn, XGBoost, PyArrow, PyYAML, pytest, RDKit, MDAnalysis, PyTorch; optional PyTorch Geometric, h5py, FreeSASA, AMBER tools. Provide `pyproject.toml`, environment lock or reproducible environment specification, README and `.gitignore`. Avoid mandatory GPU extensions for the baseline. If Windows dependencies fail, document WSL2/conda setup rather than silently skipping scientific steps.

```text
configs/{smoke,baseline,teacher,student}.yaml
src/sedgnn/{data,features,models,training,evaluation}/
scripts/
tests/{unit,integration}/
data/{raw,interim,processed}/
artifacts/{splits,features,models,reports}/
README.md
PROGRESS.md
```
Use CLI `python -m sedgnn <command>` (implement with argparse or Typer). All commands accept `--config`. Provide `inspect-data`, `prepare`, `split`, `featurize`, `train`, `evaluate`, `predict`, `distill`, `smoke`. Seed Python/NumPy/Torch and log versions, config, git revision if available, manifest and split hashes. Write atomic outputs, resumable per-system processing and explicit error logs. No hardcoded local absolute paths.

## 3. Dataset acquisition and verification
Use official source documentation, inspect real sample files and write `docs/data_sources.md` recording version, access terms, URL, actual schema, units, available fields, estimated storage and observed sample count. Suggested sources (verify current details before coding adapters):
- PDBbind: https://www.pdbbind-plus.org.cn/ — experimental affinities and complex structures. Respect access/license; support user-supplied local files.
- MISATO: https://github.com/t7morgen/misato-dataset — MD trajectories and available molecular properties.
- PLAS-20k: https://registry.opendata.aws/ai3/ — MD and computed energies; inspect actual object manifests and energy granularity; do not assume per-frame component availability.
- PLINDER: https://github.com/plinder-org/plinder — optional structural pretraining and similarity metadata.
- BindingDB: https://www.bindingdb.org/ and ChEMBL: https://www.ebi.ac.uk/chembl/ — optional sequence/ligand pretraining; experimental endpoint and assay filtering; not required for MVP.
- LP-PDBBind / BDB2020+ and CASF-2016: optional independent evaluation; verify exact split/version and remove overlap from ALL training stages.

Start with local licensed sample or a small permitted subset (e.g. 10–50 systems), then a bounded pilot (100–500 systems) only with available resources. Stream/chunk HDF5/trajectory files; avoid expanding full datasets into memory. Download scripts must support dry-run, size limits, resume, checksum if supplied and allowlisted paths. Do not invent remote paths or field names. Missing data is a valid outcome.

## 4. Canonical schema, identity and joins
Use Parquet tables plus NPZ/HDF5 for arrays (no pickle for untrusted inputs). Create a versioned manifest with `system_id`, source/version, PDB ID, chain/assembly identifiers, protein sequence hash, ligand component ID, canonical isomeric SMILES, InChIKey, ligand instance, atom mapping, topology hash, trajectory ID, replica ID, frame index, time_ps, structure path, provenance and quality flags. System ID identifies a specific protein construct and ligand instance; assay ID identifies an experimental measurement. Multiple assays and replicas must not inflate independent sample count. Match sequence/construct, chain, ligand stereochemistry, instance and atom identities; PDB ID alone is insufficient. Record ambiguous matches and reject rather than guess. Track coverage and exclusion reasons. Normalize lengths to Å, energies to kcal/mol, concentrations to M; preserve raw units and conversion metadata.

Affinity table: assay ID, system ID, endpoint, value, unit, relation, assay type, temperature, pH, source, citation/record ID. pKd = −log10(Kd in M); analogous pKi/pIC50. Reject nonpositive concentrations; use exact `=` values initially; retain censored values for optional censored likelihood. Keep distinct endpoints and incompatible conditions separate. Deduplicate cross-source measurements by identity and experimental provenance; aggregate compatible replicates robustly with count and dispersion. No arbitrary temperature or pH imputation presented as observed. Optional standard ΔG = RT ln(Kd/1 M) with explicit temperature and R=0.001987204 kcal/mol/K; if temperature unknown, label any assumed 298.15 K conversion explicitly.

**Join contract:** MISATO and PLAS trajectories are different ensembles even for identical PDB IDs. Never join their frames by index or time. Pair frame energies only if source, system, trajectory, replica, frame and atom mapping agree. If PLAS provides only component means, store at replica/system level; do not broadcast them as measured frame targets or compute fictional component variance/correlation. Use independent ensemble summaries or separate auxiliary tasks, with modality masks. Produce `join_audit.parquet` and coverage report.

## 5. Split before training or fitted preprocessing
Build a unified identity/similarity registry across labeled and auxiliary datasets. Group all frames, replicas, poses, measurements and duplicate structures of each system together. Implement random grouped split (diagnostic only), cold protein (sequence clusters, initial 30% identity with documented alignment coverage), cold ligand (Bemis–Murcko scaffold plus fingerprint similarity audit), and cold both (no overlapping protein or ligand groups; discard cross-boundary samples or use connected components, report coverage). Audit pocket similarity and near-duplicate ligands (e.g. ECFP4 Tanimoto ≥0.8 as a diagnostic, not a universal threshold). Where dates are verified, add temporal split. Reserve external test systems before any pretraining; exclude their matching groups according to the evaluation protocol. Fit scalers, imputation, feature selection and hyperparameters on training/validation only. Save immutable split manifests and assert zero forbidden overlaps. If grouping makes a meaningful split impossible, report this, do not silently relax criteria.

## 6. Structure preprocessing and feature definitions
Validate atom elements, bonds, topology/coordinate ordering, units, periodic box and missing residues. Resolve alternate locations consistently; preserve biologically relevant cofactors/metals and explicitly flag unsupported chemistry. Reject covalent ligands initially. Unwrap/image trajectory using topology and periodic boundaries where available; align protein backbone or stable pocket atoms to reference, then calculate symmetry-aware ligand RMSD where mapping permits. Do not align ligand independently for pose RMSD. Pocket: union of protein residues with heavy atoms within 8 Å of ligand across selected frames (static student uses static pocket only). Record frame selection, stride and equilibration from metadata; never presume a fixed duration. Retain replica IDs and aggregate replica statistics separately before system-level summaries. Use capped deterministic sampling (e.g. 16–32 frames per replica for GNN pilot) and report coverage; use full available trajectory for cheap summaries if feasible.

### 6.1 Static node/edge features
Atom element, formal charge, partial charge only if verified, aromaticity, donor/acceptor, hybridization, residue type, backbone flag, protein/ligand role, vdW radius if available. Covalent edge bond type; spatial edge distance with Gaussian RBF; protein–ligand contact flag. Use sparse neighbor lists (initial cutoff 6 Å, configurable), ensure intermolecular edges, cap neighbors and log graph sizes. Coordinates are not raw orientation-dependent tabular inputs. Missing values require masks. Ligand RDKit descriptors: heavy atom count, MW, logP, TPSA, HBD/HBA, rotatable bonds, ring count, formal charge, ECFP4 (2048 bits for baseline).

### 6.2 MD features
Global: aligned pocket/backbone RMSD, ligand pose RMSD, residue RMSF, ligand displacement, SASA and buried SASA if computable; mean, std, median, q10/q90. Buried SASA convention = SASA(protein)+SASA(ligand)−SASA(complex) on matched coordinates. Include selected torsion circular statistics (sin/cos means). For residues: RMSF, ligand contact occupancy, mean/min distance, H-bond occupancy. For atom pairs: candidate union of cross-interface neighbors across frames; distance mean/std/q10/q50/q90, RBF mean, contact occupancy at configurable thresholds (initial 4.5 Å), H-bond occupancy using explicit donor/acceptor geometry (initial D–A ≤3.5 Å and D–H–A ≥150° if hydrogens available). Define other interactions with documented geometry and do not claim water bridges without water coordinates. Lifetimes only with ordered frames, known sampling interval and adequate resolution; report as sampled persistence, not kinetic rates. Autocorrelation-aware uncertainty/block statistics when enough frames exist; report effective sample size limitations. Cap candidate pairs and log truncation. Aggregate each replica equally initially, report between-replica variability. Use masks for missing descriptors; missing is not physical zero.

### 6.3 Energy features
Read actual available computed ΔE_vdW, ΔE_elec, ΔG_polar, ΔG_nonpolar, total score, protocol and units. For valid frame-aligned series: mean/std/median/q10/q90; optional skew/kurtosis only with enough samples; replica variability. Derived net polar = elec + polar; net nonpolar = vdW + nonpolar; raw and per-heavy-atom/per-contact/per-buried-SASA values (guard zero denominator); energy covariance only with aligned component series. Do not assume total includes entropy; verify definition. If component means only, use means and masks; no invented distributions. If protocol differs, record source/protocol, run source-confounding diagnostics and avoid comparing incomparable quantities without qualification.

Optional pair-energy computation only with verified force-field parameters and mapped topology: Lennard-Jones 4ε[(σ/r)^12−(σ/r)^6], direct Coulomb k*q_i*q_j/(ε_r*r). Respect mixing rules, exclusions, 1–4 scaling, units and PBC. Label these as direct pair proxies, not PME or MM-PBSA decompositions. Never substitute arbitrary charges or parameters as real data. Residue energy features = sum verified cross-interface pair terms or actual decomposition from compatible tool; distinguish these definitions. MM-PBSA polar solvation generally not uniquely pairwise decomposable. Full recomputation optional, requires matching topology, solvent model and validated protocol; no automatic long jobs.

### 6.4 Structure–energy fusion features
On identical frames only, compute Pearson/Spearman correlation between ligand RMSD and total score, contact count and vdW, H-bond count and elec, buried SASA and nonpolar, selected distances and pair energies. Handle constants/short series as missing; compute within replicas then summarize. Correlations are descriptors, not causal discoveries; distance–pair energy correlation may be mechanically redundant. Never concatenate unrelated frame sequences. Persist feature definitions, units, masks, coverage, array shapes and source provenance in a feature registry.

## 7. Model implementation order
### A. Baselines (required before deep learning)
Training median; ligand ECFP/physicochemical XGBoost; protein-only sequence composition baseline; static geometry+ligand XGBoost; MD summary only; energy only; static+MD; static+energy; static+MD+energy. Use identical eligible splits and paired evaluation; report full cohort and matched complete-modality cohort separately. Use train-fitted imputation or native missing support; add masks and inspect source-only/missingness-only baselines. Implement ridge regression optional. No test hyperparameter tuning.

### B. Static 3D GNN
Implement rotation/translation invariant scalar prediction using distance-RBF message passing as first runnable model; optional EGNN with equivariant coordinate updates later. Node hidden width 128, 3–4 layers, residuals, layer norm, configurable dropout, separate protein/ligand/interface pooling. Start with small graphs. Test atom permutation, rigid transformation invariance and batching. Do not call distance-only scalar message passing an equivariant coordinate model.

### C. Dynamic teacher
Shared static frame encoder `h_t = GNN(graph_t)`. Encode frame energy vector plus masks only when legitimately aligned. Fuse via small MLP, then masked attention or mean pooling within each replica and across replicas. Separate global energy summary branch for component means. Concatenate ensemble embedding, dynamic-edge/residue summaries and ligand descriptors; MLP outputs pKd/pKi/pIC50 and optional log variance. Provide fallback for missing modalities using modality dropout and masks. Treat attention pooling as learned aggregation, not a thermodynamic partition function. No Boltzmann weighting of arbitrary MM-PBSA scores by default. For MVP implement dynamic summary graph or frame encoder + mean pooling, then add attention; compare both.

### D. Auxiliary pretraining
Use unlabeled MD/energy systems only from permitted training groups. Structure-only encoder predicts computed energy components, dynamic contact occupancy or distance summaries from static/masked geometry. For energy reconstruction, do not feed the target energy or deterministic equivalent into that head's input. Apply masked Huber loss on observed components with train-only scaling; mask missing affinity labels. Separate input-energy teacher and structure-only auxiliary branch. No pseudo experimental affinity from MM-PBSA. Optional contrastive views of same system, evaluate false-negative risk.

### E. Static student / distillation
Student receives static pocket/ligand only (no MD-derived pocket selection, energies, occupancy or target-derived features). Train with observed affinity loss plus teacher-prediction and optional projected embedding distillation on training systems only; teacher frozen and ideally out-of-fold predictions for labeled training systems to reduce memorization. Report student vs same-architecture non-distilled baseline. Evaluate experimental crystal pose and predicted/docked pose separately when available. Inference must not require MD or computed energy; report uncertainty and applicability limitations.

## 8. Training and metrics
Masked objective: affinity Huber (separate endpoint heads) + λ_energy auxiliary Huber + λ_dyn dynamics loss + λ_rank within-target comparable-assay pair ranking. Use explicit task masks, normalize by valid count; skip absent tasks without NaN. Initial configurable weights 1.0, 0.2, 0.2, 0.1 respectively; tune validation only. Starting AdamW lr=1e-3, early stopping validation pKd MAE, configurable batch/epochs, gradient clipping and checkpoint resume; these are starting values not optimized. Use ≥3 seeds for pilot where feasible. Optional heteroscedastic Gaussian NLL with bounded log variance and deep ensemble/calibration on validation. Report MAE/RMSE in pKd units, Pearson/Spearman, per-target ranking, sample counts, confidence intervals bootstrapped by independent system/protein cluster, and calibration/coverage if implemented. Never calculate metrics on synthetic data as scientific evidence. Include inference wall time and memory, hardware and whether MD preprocessing costs included.

Required ablations: static-only, ligand-only, protein-only, energy-only, MD-only, static+MD, static+energy, full teacher, shuffled energy control (within train), student without/with distillation. For missingness/source confounding, compare source-only baseline and complete-case matched cohort. Report negative results. Generate tables and plots from actual stored predictions, not hardcoded numbers.

## 9. Tests and acceptance gates
Unit tests: concentration/energy/length units; pKd sign (1 nM → 9); rigid transformation invariance; contact occupancy hand-calculated fixture; aligned ligand displacement; known LJ/Coulomb values and missing-parameter behavior; topology mapping rejection; frame join mismatch rejection; mean-only energy cannot yield variance; masked loss all-missing behavior; split leakage; train-only scaler; student cannot access privileged features. Integration test synthetic fixture (e.g. 6–12 tiny complexes with multiple frames, masks and replicas): prepare→split→featurize→train→evaluate→predict; assert artifacts and finite predictions, not performance thresholds. Add real-data integration test only when licensed sample is supplied. Use `pytest -q`; document exact pass/fail. Ensure fixtures are explicitly synthetic and separately stored.

## 10. Execution milestones
1. Inspect workspace and environment; create progress file, configs, CLI and synthetic fixtures; run tests.
2. Inspect official dataset documentation and sample files where available; build adapters and join audit; document blockers if data unavailable.
3. Implement splits, feature extraction, baseline training/evaluation; run CPU smoke pipeline.
4. Implement static GNN, dynamic teacher, auxiliary tasks and student; run small synthetic end-to-end tests and invariance tests. If dependencies block, retain runnable baseline and document exact issue.
5. With available licensed real data and approved resource budget, run small real pilot; produce matched-cohort ablation and coverage report. Expand only after verification; do not claim full-scale validation from pilot.
6. Deliver README with installation and exact CLI commands, architecture/data schema docs, reproducibility instructions, test output, model cards, predictions and metrics (if real runs performed), limitations and prioritized next steps.

Suggested command interface (implement, verify and adjust README to actual behavior):
```bash
python -m pip install -e .
pytest -q
python -m sedgnn smoke --config configs/smoke.yaml
python -m sedgnn inspect-data --config configs/baseline.yaml
python -m sedgnn prepare --config configs/baseline.yaml
python -m sedgnn split --config configs/baseline.yaml
python -m sedgnn featurize --config configs/baseline.yaml
python -m sedgnn train --config configs/baseline.yaml
python -m sedgnn evaluate --config configs/baseline.yaml
python -m sedgnn train --config configs/teacher.yaml
python -m sedgnn distill --config configs/student.yaml
python -m sedgnn predict --config configs/student.yaml
```
At completion summarize files actually created, commands actually executed, test outcomes, data availability, metrics only if measured, and remaining blockers. Do not stop at a plan; implement all feasible milestones now within the agent's permissions and resources.
