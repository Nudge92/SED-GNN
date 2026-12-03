"""Run the tabular roster: multi-seed, two cohorts, with controls.

What this produces, all from stored predictions rather than from numbers typed
into a report:

``predictions.parquet``   one row per (model, seed, cohort, fold, system)
``metrics.parquet``       per (model, seed, cohort, fold) metrics
``metrics_pooled.parquet`` seed-averaged metrics with grouped bootstrap CIs
``comparisons.parquet``   paired cluster-bootstrap deltas against a reference
``importance/``           per-model feature importance

Cohorts (AGENTS.md section 7A/8):

``full``            every system with a target, modality present or not
``complete_case``   only systems where every modality the roster uses exists,
                    so an "MD helps" claim is not a claim about which systems
                    happen to have MD
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..common.io import ensure_dir, read_npz, write_json, write_parquet
from ..common.runctx import get_logger
from ..data.splits import Split
from ..data.targets import TargetSet
from ..evaluation.metrics import per_target_ranking, regression_metrics
from ..evaluation.pooling import compare_predictions, group_vector, pool_predictions
from ..features.energy import shuffle_energy_control
from ..models.baselines import (
    DesignMatrix,
    ModelSpec,
    build_design_matrix,
    default_roster,
    fit_model,
    select_columns,
)

log = get_logger("sedgnn.train")

MODALITY_MASK_COLUMNS = ("has_static", "has_md", "has_energy", "has_fusion", "has_protein_sequence")


@dataclass
class RosterResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    pooled: pd.DataFrame
    comparisons: pd.DataFrame
    summary: dict[str, Any]


def load_ecfp(path: str | Path) -> dict[str, np.ndarray]:
    data = read_npz(path)
    return {str(s): row for s, row in zip(data["system_id"], data["bits"])}


#: modality -> the availability column that says whether a system has it
MODALITY_MASK = {
    "md": "has_md",
    "energy": "has_energy",
    "fusion": "has_fusion",
    "protein": "has_protein_sequence",
}


def complete_case_systems(
    features: pd.DataFrame, roster: Sequence[ModelSpec]
) -> tuple[list[str], dict[str, Any]]:
    """Systems where every modality the roster can actually use is present.

    ★ "can actually use" is the whole point. Requiring every modality any model
    *mentions* empties the cohort as soon as one modality is missing from the
    whole dataset: with no MD at all, `has_md` is False everywhere, the
    intersection is empty, and the matched comparison EXPERIMENTS.md asks for
    silently disappears — which is exactly what happened on the 18,308-system
    run (train=0 test=0, cohort skipped). The cohort then falls back to `full`,
    where only 40% of systems carry energy, so an energy effect is diluted by a
    factor of ~2.5 and reads as nothing.

    A modality that no system has is therefore dropped from the requirement and
    reported, instead of being allowed to void the cohort.
    """
    needed = {m for spec in roster for m in spec.modalities}
    mask_cols, dropped = [], []
    for mod in sorted(needed):
        col = MODALITY_MASK.get(mod)
        if not col or col not in features.columns:
            continue
        present = int(features[col].fillna(False).astype(bool).sum())
        if present == 0:
            dropped.append(mod)      # absent dataset-wide: requiring it empties the cohort
        else:
            mask_cols.append(col)
    info: dict[str, Any] = {
        "modalities_required": [c for c in mask_cols],
        "modalities_absent_dataset_wide": dropped,
        "n_features_rows": int(len(features)),
    }
    if not mask_cols:
        info["n_complete_case"] = int(len(features))
        return [str(s) for s in features.index], info
    ok = features[mask_cols].fillna(False).astype(bool).all(axis=1)
    info["n_complete_case"] = int(ok.sum())
    return [str(s) for s in features.index[ok]], info


def group_vector(system_ids: Sequence[str], registry_frame: pd.DataFrame, column: str) -> list[str]:
    lookup = registry_frame.set_index("system_id")[column].to_dict()
    return [str(lookup.get(str(s), f"UNKNOWN::{s}")) for s in system_ids]


def run_roster(
    features: pd.DataFrame,
    targets: TargetSet,
    split: Split,
    registry_frame: pd.DataFrame,
    out_dir: str | Path,
    *,
    roster: Sequence[ModelSpec] | None = None,
    ecfp: Mapping[str, np.ndarray] | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    cohorts: Sequence[str] = ("full", "complete_case"),
    reference_model: str = "static_ligand",
    n_bootstrap: int = 2000,
    shuffled_energy_control: bool = True,
    is_synthetic: bool = False,
) -> RosterResult:
    out = ensure_dir(out_dir)
    roster = list(roster or default_roster(include_ecfp=ecfp is not None))

    labelled = [s for s in targets.system_ids if s in set(map(str, features.index))]
    assign = split.assignment()
    folds = {
        name: [s for s in labelled if assign.get(s) == name]
        for name in ("train", "val", "test", "external_test")
    }
    log.info(
        "roster: %d models x %d seeds; train=%d val=%d test=%d external=%d",
        len(roster),
        len(seeds),
        *(len(folds[k]) for k in ("train", "val", "test", "external_test")),
    )
    if len(folds["train"]) < 5:
        raise RuntimeError(
            f"only {len(folds['train'])} labelled training systems; refusing to train. "
            "Increase the system limit or check the split."
        )

    pred_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    imp_dir = ensure_dir(out / "importance")
    t_start = time.time()

    complete_case_info: dict[str, Any] = {}
    for cohort in cohorts:
        if cohort == "complete_case":
            allowed_list, cc_info = complete_case_systems(features, roster)
            allowed = set(allowed_list)
            complete_case_info = cc_info
            if cc_info["modalities_absent_dataset_wide"]:
                log.warning(
                    "complete_case: modality %s is absent from every system, so it was "
                    "dropped from the requirement (otherwise the cohort would be empty)",
                    cc_info["modalities_absent_dataset_wide"],
                )
            cohort_folds = {k: [s for s in v if s in allowed] for k, v in folds.items()}
            if len(cohort_folds["train"]) < 5 or len(cohort_folds["test"]) < 3:
                log.warning(
                    "complete_case cohort too small (train=%d test=%d); skipping it",
                    len(cohort_folds["train"]),
                    len(cohort_folds["test"]),
                )
                continue
        else:
            cohort_folds = folds

        feat_cohort = features.loc[[s for s in features.index if str(s) in set(sum(cohort_folds.values(), []))]]

        specs: list[tuple[ModelSpec, pd.DataFrame]] = [(spec, feat_cohort) for spec in roster]
        if shuffled_energy_control:
            shuffled = shuffle_energy_control(
                feat_cohort.reset_index(), cohort_folds["train"], seed=12345
            ).set_index("system_id")
            for spec in roster:
                if "energy" in spec.modalities and spec.name == "static_ligand_energy":
                    control = ModelSpec(
                        name="static_ligand_energy_SHUFFLED",
                        kind=spec.kind,
                        modalities=spec.modalities,
                        use_ecfp=spec.use_ecfp,
                        params=spec.params,
                        description="negative control: energy features permuted among train systems",
                    )
                    specs.append((control, shuffled))

        for spec, frame in specs:
            cols = select_columns(frame, spec)
            if spec.kind != "median" and not cols and not (
                spec.use_source_indicator or spec.use_ecfp or spec.use_missingness_only
            ):
                skipped.append(
                    {
                        "model": spec.name,
                        "cohort": cohort,
                        "reason": "no informative feature columns for modalities "
                        + ",".join(spec.modalities)
                        + " in this dataset",
                    }
                )
                log.warning(
                    "%s: skipped (modalities %s absent from this dataset)",
                    spec.name,
                    ",".join(spec.modalities) or "none",
                )
                continue
            dm_all = build_design_matrix(frame, spec, ecfp=ecfp if spec.use_ecfp else None)
            for seed in seeds:
                dm_tr = dm_all.subset(cohort_folds["train"])
                dm_va = dm_all.subset(cohort_folds["val"])
                y_tr = targets.y(dm_tr.index)
                y_va = targets.y(dm_va.index) if dm_va.index else np.array([])
                try:
                    fitted = fit_model(spec, dm_tr, y_tr, dm_va, y_va, seed=seed)
                except Exception as exc:
                    log.warning("%s seed=%d failed: %s", spec.name, seed, exc)
                    continue

                if seed == seeds[0] and cohort == cohorts[0]:
                    imp = fitted.feature_importance()
                    if imp is not None:
                        write_parquet(imp.head(200), imp_dir / f"{spec.name}.parquet")
                    try:
                        import joblib

                        joblib.dump(
                            {
                                "fitted": fitted,
                                "endpoint": targets.endpoint,
                                "split_scheme": split.scheme,
                                "split_hash": split.hash,
                                "train_systems": list(dm_tr.index),
                                "cohort": cohort,
                                "seed": int(seed),
                                "is_synthetic": bool(is_synthetic),
                            },
                            ensure_dir(out / "fitted") / f"{spec.name}_seed{seed}.joblib",
                        )
                    except Exception as exc:
                        log.warning("could not persist %s: %s", spec.name, exc)

                for fold_name in ("train", "val", "test", "external_test"):
                    ids = cohort_folds[fold_name]
                    if not ids:
                        continue
                    dm = dm_all.subset(ids)
                    if not dm.index:
                        continue
                    y = targets.y(dm.index)
                    p = fitted.predict(dm)
                    for sid, yt, yp in zip(dm.index, y, p):
                        pred_rows.append(
                            {
                                "model": spec.name,
                                "kind": spec.kind,
                                "cohort": cohort,
                                "fold": fold_name,
                                "seed": int(seed),
                                "system_id": sid,
                                "endpoint": targets.endpoint,
                                "y_true": float(yt),
                                "y_pred": float(yp),
                                "is_synthetic": bool(is_synthetic),
                            }
                        )
                    m = regression_metrics(y, p)
                    groups = group_vector(dm.index, registry_frame, "protein_group")
                    m.update(per_target_ranking(y, p, groups))
                    metric_rows.append(
                        {
                            "model": spec.name,
                            "cohort": cohort,
                            "fold": fold_name,
                            "seed": int(seed),
                            "n_features": len(dm.columns),
                            "best_iteration": fitted.best_iteration,
                            "is_synthetic": bool(is_synthetic),
                            **m,
                        }
                    )

    predictions = pd.DataFrame(pred_rows)
    metrics = pd.DataFrame(metric_rows)
    if predictions.empty:
        raise RuntimeError("no predictions were produced")
    write_parquet(predictions, out / "predictions.parquet")
    write_parquet(metrics, out / "metrics.parquet")

    pooled = pool_predictions(predictions, metrics, registry_frame, n_bootstrap)
    write_parquet(pooled, out / "metrics_pooled.parquet")
    comparisons = compare_predictions(predictions, registry_frame, reference_model, n_bootstrap)
    write_parquet(comparisons, out / "comparisons.parquet")

    summary = {
        "complete_case": complete_case_info,
        "endpoint": targets.endpoint,
        "split_scheme": split.scheme,
        "split_hash": split.hash,
        "n_models": int(predictions["model"].nunique()),
        "seeds": list(map(int, seeds)),
        "cohorts": sorted(predictions["cohort"].unique().tolist()),
        "fold_sizes": {k: len(v) for k, v in folds.items()},
        "target_stats": targets.stats,
        "skipped_models": skipped,
        "wall_seconds": float(time.time() - t_start),
        "is_synthetic": bool(is_synthetic),
        "evidence_status": (
            "SYNTHETIC - plumbing check only, not a scientific result"
            if is_synthetic
            else "real experimental targets"
        ),
    }
    write_json(summary, out / "train_summary.json")
    return RosterResult(predictions, metrics, pooled, comparisons, summary)
