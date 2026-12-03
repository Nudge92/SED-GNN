"""Metrics, grouped bootstrap confidence intervals and paired comparisons.

Three rules that the rest of the project depends on:

1. The bootstrap resamples **independent groups** (protein cluster by default),
   not rows. Resampling rows of a dataset where one protein appears 40 times
   produces a confidence interval several times too narrow.
2. A difference between two models is tested **paired on the same systems**,
   because the two models' errors are strongly correlated.
3. Metrics computed on synthetic rows are tagged ``is_synthetic`` and the
   report refuses to present them as evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    n = y_true.size
    if n == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "pearson_r": np.nan, "spearman_r": np.nan, "r2": np.nan}
    err = y_pred - y_true
    out = {
        "n": int(n),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
    }
    if n >= 3 and np.std(y_true) > 0 and np.std(y_pred) > 0:
        out["pearson_r"] = float(np.corrcoef(y_true, y_pred)[0, 1])
        out["spearman_r"] = float(stats.spearmanr(y_true, y_pred).statistic)
        ss_res = float(np.sum(err**2))
        ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
        out["r2"] = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan
    else:
        out["pearson_r"] = np.nan
        out["spearman_r"] = np.nan
        out["r2"] = np.nan
    return out


def per_target_ranking(
    y_true: np.ndarray, y_pred: np.ndarray, target_group: Sequence[str], min_per_target: int = 3
) -> dict[str, float]:
    """Mean within-target Spearman, which is what a screening use case needs."""
    df = pd.DataFrame({"y": y_true, "p": y_pred, "g": list(target_group)}).dropna()
    rhos: list[float] = []
    sizes: list[int] = []
    for _, sub in df.groupby("g"):
        if len(sub) < min_per_target or sub["y"].std() == 0 or sub["p"].std() == 0:
            continue
        rhos.append(float(stats.spearmanr(sub["y"], sub["p"]).statistic))
        sizes.append(len(sub))
    if not rhos:
        return {"per_target_spearman_mean": np.nan, "n_targets_scored": 0, "n_in_scored_targets": 0}
    return {
        "per_target_spearman_mean": float(np.mean(rhos)),
        "per_target_spearman_median": float(np.median(rhos)),
        "n_targets_scored": len(rhos),
        "n_in_scored_targets": int(np.sum(sizes)),
    }


#: Below this many independent groups a cluster bootstrap cannot say anything.
#: With one group every resample is the same sample and the interval collapses to
#: a point, which reads as infinite precision. That happened on a real run, so
#: the floor is enforced here rather than left to the caller.
MIN_BOOTSTRAP_GROUPS = 5


@dataclass
class BootstrapResult:
    statistic: float
    lower: float
    upper: float
    n_resamples: int
    n_groups: int
    level: float
    status: str = "ok"

    def as_dict(self, prefix: str = "") -> dict[str, Any]:
        return {
            f"{prefix}value": self.statistic,
            f"{prefix}ci_low": self.lower,
            f"{prefix}ci_high": self.upper,
            f"{prefix}n_groups": float(self.n_groups),
            f"{prefix}ci_status": self.status,
        }


def grouped_bootstrap(
    values: Mapping[str, np.ndarray],
    groups: Sequence[str],
    statistic,
    n_resamples: int = 2000,
    level: float = 0.95,
    seed: int = 0,
    min_groups: int = MIN_BOOTSTRAP_GROUPS,
) -> BootstrapResult:
    """Cluster bootstrap over ``groups``.

    ``values`` maps array names to equal-length arrays; ``statistic`` takes the
    resampled dict and returns a float. With fewer than ``min_groups`` distinct
    groups the point estimate is returned with a NaN interval and a status of
    ``too_few_groups:<n>`` -- never a narrow interval that looks confident.
    """
    g = np.asarray(list(groups))
    uniq = np.unique(g)
    index_of = {u: np.where(g == u)[0] for u in uniq}
    rng = np.random.default_rng(seed)
    base = float(statistic({k: np.asarray(v) for k, v in values.items()}))
    if uniq.size < min_groups:
        return BootstrapResult(
            base, np.nan, np.nan, 0, int(uniq.size), level, f"too_few_groups:{uniq.size}"
        )
    draws = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        pick = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([index_of[p] for p in pick])
        try:
            draws[b] = float(statistic({k: np.asarray(v)[idx] for k, v in values.items()}))
        except Exception:
            draws[b] = np.nan
    draws = draws[np.isfinite(draws)]
    if draws.size == 0:
        return BootstrapResult(
            base, np.nan, np.nan, 0, int(uniq.size), level, "all_resamples_undefined"
        )
    alpha = (1.0 - level) / 2.0
    return BootstrapResult(
        base,
        float(np.quantile(draws, alpha)),
        float(np.quantile(draws, 1.0 - alpha)),
        int(draws.size),
        int(uniq.size),
        level,
        "ok",
    )


def _mae(d: Mapping[str, np.ndarray]) -> float:
    return float(np.mean(np.abs(d["pred"] - d["true"])))


def _rmse(d: Mapping[str, np.ndarray]) -> float:
    return float(np.sqrt(np.mean((d["pred"] - d["true"]) ** 2)))


def _pearson(d: Mapping[str, np.ndarray]) -> float:
    if np.std(d["true"]) == 0 or np.std(d["pred"]) == 0:
        return np.nan
    return float(np.corrcoef(d["true"], d["pred"])[0, 1])


def _spearman(d: Mapping[str, np.ndarray]) -> float:
    if np.std(d["true"]) == 0 or np.std(d["pred"]) == 0:
        return np.nan  # a constant series has no rank correlation
    return float(stats.spearmanr(d["true"], d["pred"]).statistic)


METRIC_FUNCS = {"mae": _mae, "rmse": _rmse, "pearson_r": _pearson, "spearman_r": _spearman}


def bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: Sequence[str],
    metrics: Sequence[str] = ("mae", "rmse", "pearson_r", "spearman_r"),
    n_resamples: int = 2000,
    seed: int = 0,
    min_groups: int = MIN_BOOTSTRAP_GROUPS,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in metrics:
        res = grouped_bootstrap(
            {"true": np.asarray(y_true, float), "pred": np.asarray(y_pred, float)},
            groups,
            METRIC_FUNCS[m],
            n_resamples=n_resamples,
            seed=seed,
            min_groups=min_groups,
        )
        out.update(res.as_dict(prefix=f"{m}_"))
    return out


def paired_difference(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    groups: Sequence[str],
    metric: str = "mae",
    n_resamples: int = 2000,
    seed: int = 0,
    min_groups: int = MIN_BOOTSTRAP_GROUPS,
) -> dict[str, Any]:
    """Cluster-bootstrap CI for metric(b) - metric(a) on identical systems.

    Negative means model ``b`` is better for error metrics. The CI excluding
    zero is the only claim of a difference this project makes.
    """
    func = METRIC_FUNCS[metric]

    def stat(d: Mapping[str, np.ndarray]) -> float:
        return func({"true": d["true"], "pred": d["b"]}) - func({"true": d["true"], "pred": d["a"]})

    res = grouped_bootstrap(
        {
            "true": np.asarray(y_true, float),
            "a": np.asarray(pred_a, float),
            "b": np.asarray(pred_b, float),
        },
        groups,
        stat,
        n_resamples=n_resamples,
        seed=seed,
        min_groups=min_groups,
    )
    excludes_zero = bool(
        res.status == "ok"
        and np.isfinite(res.lower)
        and np.isfinite(res.upper)
        and (res.lower > 0 or res.upper < 0)
    )
    return {
        f"delta_{metric}": res.statistic,
        f"delta_{metric}_ci_low": res.lower,
        f"delta_{metric}_ci_high": res.upper,
        "n_groups": float(res.n_groups),
        "ci_status": res.status,
        "ci_excludes_zero": float(excludes_zero),
    }


def benjamini_hochberg(pvalues: Sequence[float], alpha: float = 0.05) -> dict[str, Any]:
    p = np.asarray(list(pvalues), dtype=float)
    ok = np.isfinite(p)
    out = np.full(p.shape, np.nan)
    if ok.sum() == 0:
        return {"q_values": out.tolist(), "n_significant": 0, "alpha": alpha}
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx], kind="stable")]
    m = order.size
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        q = min(prev, p[i] * m / (rank + 1))
        out[i] = q
        prev = q
    return {
        "q_values": out.tolist(),
        "n_significant": int(np.nansum(out <= alpha)),
        "alpha": alpha,
    }


def permutation_test(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    statistic: str = "spearman_r",
    n_permutations: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Label-permutation test that the association is better than chance."""
    func = METRIC_FUNCS[statistic]
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    observed = func({"true": y_true, "pred": y_pred})
    rng = np.random.default_rng(seed)
    count = 0
    valid = 0
    for _ in range(n_permutations):
        perm = rng.permutation(y_true)
        val = func({"true": perm, "pred": y_pred})
        if np.isfinite(val):
            valid += 1
            if abs(val) >= abs(observed):
                count += 1
    p = (count + 1) / (valid + 1) if valid else np.nan
    return {f"{statistic}_observed": float(observed), "p_permutation": float(p), "n_valid": float(valid)}


def calibration_coverage(
    y_true: np.ndarray, y_pred: np.ndarray, y_sigma: np.ndarray, level: float = 0.95
) -> dict[str, float]:
    """Empirical coverage of a Gaussian predictive interval."""
    z = stats.norm.ppf(0.5 + level / 2.0)
    lo = y_pred - z * y_sigma
    hi = y_pred + z * y_sigma
    inside = (y_true >= lo) & (y_true <= hi)
    return {
        "nominal_coverage": level,
        "empirical_coverage": float(np.mean(inside)),
        "mean_interval_width": float(np.mean(hi - lo)),
        "n": int(len(y_true)),
    }
