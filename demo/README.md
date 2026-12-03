# Demo app

A Streamlit front end for the deployed model: upload a protein PDB and a ligand
SDF with a bound pose, get a pKd estimate.

```bash
conda env create -f ../env/environment-demo.yml
conda activate sedgnn_demo
streamlit run app.py --server.address 127.0.0.1
```

`--server.address 127.0.0.1` is not optional-by-taste: Streamlit's default binds
to every interface, which puts the app on the local network.

## It needs a trained model

The repository ships no model weights (see [`../docs/DATA.md`](../docs/DATA.md)),
so the app starts, reports that no fitted model was found, names the command
that produces one, and stops. Train it first:

```bash
python -m sedgnn train --config configs/pdbbind_all_r3.yaml
```

The app looks for `artifacts/models/pdbbind_all_r3/cold_protein/fitted/static_ligand_seed0.joblib`,
then for the same file under `pdbbind_all/`.

## What it is, and what it is not

**It is the training code.** Every number the app shows comes from
`sedgnn.serving.predict_complex`, which calls the same feature functions and the
same design-matrix builder as training. With a PDBbind pocket file as input it
reproduces the stored benchmark predictions to a maximum difference of
**0.00e+00** across 25 complexes (`tests/unit/test_serving.py`).

**It is not a measurement.** The app says so on its front page: mean absolute
error on the external set is 1.24 log units, about seventeen-fold in affinity.

## Input notes

| Input | Requirement |
|---|---|
| Protein PDB | a whole protein is accepted and cut to residues within 8 Å of the ligand. That approximation moves the prediction by a median of 0.037 and at most 0.406 pKd (measured on 25 complexes), so tick the "already a pocket" box when you have one |
| Ligand SDF | **3D with the bound pose**, in the protein's coordinate frame. 2D SDFs are rejected rather than silently embedded |

Three defects were found by comparing the app against the benchmark rather than
by reading the code: the serving path was stripping hydrogens where training did
not (shifting the hydrogen-bond count), strict SDF parsing rejected two valid
files, and a 2D SDF reached XGBoost as a shape mismatch instead of a clear
error. All three are fixed and covered by tests.

## Language

The interface text is Korean. The code, and this file, are not.
