"""Tabular baselines, in the order AGENTS.md section 7A requires.

The roster is designed so that each added modality has a comparison partner on
the *same* systems and the *same* split. Two of the entries are controls rather
than models:

``source_only``        only the data-source indicator. If this scores well, the
                       score is about which dataset a row came from.
``missingness_only``   only the modality masks. If this scores well, the score
                       is about which modality happened to be available.

Preprocessing that learns anything (imputation, scaling) is fitted on train
only. XGBoost uses its native missing-value handling, so nothing is imputed for
it; the mask columns are still supplied so the model can condition on
availability instead of inferring it from an imputed constant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

MODALITY_PREFIXES: dict[str, tuple[str, ...]] = {
    "ligand": ("lig_",),
    "protein": ("prot_",),
    "static": ("st_",),
    "md": ("md_",),
    "energy": ("en_",),
    "fusion": ("fus_",),
}
MASK_FOR_MODALITY = {
    "md": "has_md",
    "energy": "has_energy",
    "fusion": "has_fusion",
    "protein": "has_protein_sequence",
}
META_COLUMNS = {
    "system_id",
    "source",
    "graph_path",
    "graph_n_nodes",
    "graph_n_edges",
    "featurize_seconds",
    "energy_level_frame",
}


@dataclass
class ModelSpec:
    name: str
    kind: str                      # median | xgboost | ridge
    modalities: tuple[str, ...] = ()
    use_ecfp: bool = False
    use_masks: bool = True
    use_source_indicator: bool = False
    use_missingness_only: bool = False
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""


def default_roster(include_ecfp: bool = True) -> list[ModelSpec]:
    xgb_params = {
        "n_estimators": 600,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 3.0,
        "reg_lambda": 1.0,
        "early_stopping_rounds": 50,
    }
    roster = [
        ModelSpec("train_median", "median", (), description="predict the training median"),
        ModelSpec(
            "source_only",
            "xgboost",
            (),
            use_source_indicator=True,
            use_masks=False,
            params=xgb_params,
            description="control: data-source indicator only",
        ),
        ModelSpec(
            "missingness_only",
            "xgboost",
            (),
            use_missingness_only=True,
            use_masks=False,
            params=xgb_params,
            description="control: modality availability masks only",
        ),
        ModelSpec(
            "protein_only",
            "xgboost",
            ("protein",),
            params=xgb_params,
            description="protein sequence composition only",
        ),
        ModelSpec(
            "ligand_only",
            "xgboost",
            ("ligand",),
            use_ecfp=include_ecfp,
            params=xgb_params,
            description="ligand descriptors (+ECFP4) only",
        ),
        ModelSpec(
            "static_only",
            "xgboost",
            ("static",),
            params=xgb_params,
            description="static interface geometry only",
        ),
        ModelSpec(
            "md_only",
            "xgboost",
            ("md",),
            params=xgb_params,
            description="MD ensemble summaries only",
        ),
        ModelSpec(
            "energy_only",
            "xgboost",
            ("energy",),
            params=xgb_params,
            description="computed energy descriptors only",
        ),
        ModelSpec(
            "static_ligand",
            "xgboost",
            ("static", "ligand"),
            use_ecfp=include_ecfp,
            params=xgb_params,
            description="static geometry + ligand",
        ),
        ModelSpec(
            "static_ligand_md",
            "xgboost",
            ("static", "ligand", "md"),
            use_ecfp=include_ecfp,
            params=xgb_params,
            description="static + ligand + MD",
        ),
        ModelSpec(
            "static_ligand_energy",
            "xgboost",
            ("static", "ligand", "energy"),
            use_ecfp=include_ecfp,
            params=xgb_params,
            description="static + ligand + energy",
        ),
        ModelSpec(
            "full_tabular",
            "xgboost",
            ("static", "ligand", "md", "energy", "fusion"),
            use_ecfp=include_ecfp,
            params=xgb_params,
            description="every tabular modality",
        ),
        ModelSpec(
            "full_tabular_ridge",
            "ridge",
            ("static", "ligand", "md", "energy", "fusion"),
            use_ecfp=False,
            params={"alpha": 1.0},
            description="linear reference for the full tabular set",
        ),
    ]
    return roster


def select_columns(frame: pd.DataFrame, spec: ModelSpec) -> list[str]:
    """Columns this spec may use, with absent modalities contributing nothing.

    A modality's availability mask is added only when that modality actually
    supplies feature columns *and* at least one system has it. Adding the mask
    unconditionally was a real bug: on a dataset with no MD at all, ``md_only``
    received the all-False ``has_md`` column, trained on it, and appeared in the
    results table as a constant predictor instead of being skipped.
    """
    cols: list[str] = []
    if spec.use_missingness_only:
        return sorted([c for c in frame.columns if c.startswith("has_")])
    for mod in spec.modalities:
        prefixes = MODALITY_PREFIXES[mod]
        mod_cols = sorted(
            c for c in frame.columns if c.startswith(prefixes) and c not in META_COLUMNS
        )
        if not mod_cols:
            continue
        # a column present but entirely missing carries no information
        informative = [c for c in mod_cols if frame[c].notna().any()]
        if not informative:
            continue
        cols.extend(informative)
        mask_col = MASK_FOR_MODALITY.get(mod)
        if spec.use_masks and mask_col and mask_col in frame.columns:
            mask_vals = frame[mask_col].fillna(False).astype(bool)
            if bool(mask_vals.any()):
                cols.append(mask_col)
    return sorted(dict.fromkeys(cols))


@dataclass
class DesignMatrix:
    X: np.ndarray
    columns: list[str]
    index: list[str]

    def subset(self, system_ids: Sequence[str]) -> "DesignMatrix":
        pos = {s: i for i, s in enumerate(self.index)}
        keep = [pos[s] for s in system_ids if s in pos]
        return DesignMatrix(self.X[keep], self.columns, [self.index[i] for i in keep])


def build_design_matrix(
    frame: pd.DataFrame,
    spec: ModelSpec,
    ecfp: Mapping[str, np.ndarray] | None = None,
) -> DesignMatrix:
    """Assemble the feature matrix for one model spec.

    ``frame`` is indexed by system_id. Boolean columns become 0/1 floats; every
    other column keeps its NaNs, which is what lets XGBoost branch on missing.
    """
    index = [str(s) for s in frame.index]
    cols = select_columns(frame, spec)
    blocks: list[np.ndarray] = []
    names: list[str] = []
    if cols:
        sub = frame[cols].copy()
        for c in cols:
            if sub[c].dtype == bool or str(sub[c].dtype) == "boolean":
                sub[c] = sub[c].astype(float)
        blocks.append(sub.to_numpy(dtype=float))
        names.extend(cols)
    if spec.use_source_indicator and "source" in frame.columns:
        dummies = pd.get_dummies(frame["source"].astype(str), prefix="source")
        blocks.append(dummies.to_numpy(dtype=float))
        names.extend(list(dummies.columns))
    if spec.use_ecfp and ecfp is not None:
        mat = np.vstack([ecfp[s] for s in index]).astype(float)
        blocks.append(mat)
        names.extend([f"ecfp4_{i}" for i in range(mat.shape[1])])
    if not blocks:
        blocks.append(np.zeros((len(index), 1), dtype=float))
        names.append("constant")
    return DesignMatrix(np.hstack(blocks), names, index)


class TrainOnlyPreprocessor:
    """Median imputation + standardisation, fitted on train rows only."""

    def __init__(self) -> None:
        self.median_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "TrainOnlyPreprocessor":
        with np.errstate(all="ignore"):
            med = np.nanmedian(X, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        filled = np.where(np.isfinite(X), X, med)
        self.median_ = med
        self.mean_ = filled.mean(axis=0)
        scale = filled.std(axis=0)
        self.scale_ = np.where(scale > 1e-12, scale, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.median_ is None:
            raise RuntimeError("preprocessor used before fit")
        filled = np.where(np.isfinite(X), X, self.median_)
        return (filled - self.mean_) / self.scale_


@dataclass
class FittedModel:
    spec: ModelSpec
    columns: list[str]
    model: Any
    preprocessor: TrainOnlyPreprocessor | None
    constant: float | None
    n_train: int
    best_iteration: int | None = None

    def predict(self, dm: DesignMatrix) -> np.ndarray:
        if self.spec.kind == "median":
            return np.full(dm.X.shape[0], float(self.constant))
        X = dm.X
        if self.preprocessor is not None:
            X = self.preprocessor.transform(X)
        return np.asarray(self.model.predict(X), dtype=float).ravel()

    def feature_importance(self) -> pd.DataFrame | None:
        if self.spec.kind == "xgboost":
            booster = self.model.get_booster()
            score = booster.get_score(importance_type="gain")
            rows = []
            for i, name in enumerate(self.columns):
                rows.append({"feature": name, "gain": float(score.get(f"f{i}", 0.0))})
            return pd.DataFrame(rows).sort_values("gain", ascending=False)
        if self.spec.kind == "ridge":
            return pd.DataFrame(
                {"feature": self.columns, "coefficient": np.asarray(self.model.coef_).ravel()}
            ).assign(abs_coef=lambda d: d["coefficient"].abs()).sort_values("abs_coef", ascending=False)
        return None


def fit_model(
    spec: ModelSpec,
    dm_train: DesignMatrix,
    y_train: np.ndarray,
    dm_val: DesignMatrix | None = None,
    y_val: np.ndarray | None = None,
    seed: int = 0,
) -> FittedModel:
    if spec.kind == "median":
        return FittedModel(spec, dm_train.columns, None, None, float(np.median(y_train)), len(y_train))

    if spec.kind == "ridge":
        from sklearn.linear_model import Ridge

        pre = TrainOnlyPreprocessor().fit(dm_train.X)
        model = Ridge(alpha=float(spec.params.get("alpha", 1.0)), random_state=seed)
        model.fit(pre.transform(dm_train.X), y_train)
        return FittedModel(spec, dm_train.columns, model, pre, None, len(y_train))

    if spec.kind == "xgboost":
        import xgboost as xgb

        params = dict(spec.params)
        early = params.pop("early_stopping_rounds", None)
        has_val = dm_val is not None and y_val is not None and len(y_val) >= 5
        model = xgb.XGBRegressor(
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=max(1, (__import__("os").cpu_count() or 2) // 2),
            tree_method="hist",
            early_stopping_rounds=early if has_val else None,
            **params,
        )
        fit_kwargs: dict[str, Any] = {"verbose": False}
        if has_val:
            fit_kwargs["eval_set"] = [(dm_val.X, y_val)]
        model.fit(dm_train.X, y_train, **fit_kwargs)
        best = getattr(model, "best_iteration", None)
        return FittedModel(spec, dm_train.columns, model, None, None, len(y_train), best)

    raise ValueError(f"unknown model kind {spec.kind!r}")
