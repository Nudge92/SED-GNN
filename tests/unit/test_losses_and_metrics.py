"""Masked losses and the statistics that decide whether a difference is real."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sedgnn.evaluation import metrics
from sedgnn.training import losses


def test_masked_huber_ignores_missing_entries():
    pred = torch.tensor([1.0, 5.0, 2.0])
    target = torch.tensor([1.0, 999.0, 3.0])
    mask = torch.tensor([1.0, 0.0, 1.0])
    got = losses.masked_huber(pred, target, mask)
    # only entries 0 and 2 count: errors 0 and -1 -> huber 0 and 0.5
    assert float(got) == pytest.approx(0.25)


def test_masked_huber_all_missing_is_zero_and_differentiable():
    pred = torch.zeros(4, requires_grad=True)
    target = torch.full((4,), float("nan"))
    mask = torch.zeros(4)
    loss = losses.masked_huber(pred, target, mask)
    assert float(loss) == 0.0
    loss.backward()
    assert torch.isfinite(pred.grad).all()
    assert float(pred.grad.abs().sum()) == 0.0


def test_masked_huber_nan_targets_under_mask_do_not_poison_the_loss():
    pred = torch.tensor([1.0, 2.0])
    target = torch.tensor([1.5, float("nan")])
    mask = torch.tensor([1.0, 0.0])
    loss = losses.masked_huber(pred, target, mask)
    assert torch.isfinite(loss)


def test_masked_loss_normalises_by_valid_count_not_batch_size():
    pred = torch.tensor([0.0, 0.0, 0.0, 0.0])
    target = torch.tensor([1.0, 0.0, 0.0, 0.0])
    one_valid = losses.masked_huber(pred, target, torch.tensor([1.0, 0.0, 0.0, 0.0]))
    all_valid = losses.masked_huber(pred, target, torch.ones(4))
    assert float(one_valid) == pytest.approx(0.5)
    assert float(all_valid) == pytest.approx(0.125)


def test_multitask_loss_skips_an_absent_endpoint():
    pred = {"pKd": torch.tensor([1.0, 2.0]), "pIC50": torch.tensor([0.0, 0.0])}
    target = {"pKd": torch.tensor([1.0, 2.0]), "pIC50": torch.tensor([float("nan")] * 2)}
    mask = {"pKd": torch.ones(2), "pIC50": torch.zeros(2)}
    out = losses.multitask_loss(pred, target, mask)
    assert torch.isfinite(out.total)
    assert float(out.parts["affinity_pIC50"]) == 0.0
    assert out.counts["affinity_pIC50"] == 0


def test_gaussian_nll_log_variance_is_bounded():
    pred = torch.zeros(3)
    target = torch.zeros(3)
    mask = torch.ones(3)
    huge = losses.gaussian_nll(pred, target, torch.full((3,), -1000.0), mask)
    assert torch.isfinite(huge)
    assert float(huge) == pytest.approx(0.5 * -6.0, abs=1e-5)


def test_ranking_loss_only_pairs_same_target_and_assay():
    pred = torch.tensor([1.0, 2.0])
    target = torch.tensor([2.0, 1.0])  # the model has the order backwards
    mask = torch.ones(2)
    same = losses.within_target_ranking_loss(pred, target, mask, ["T1", "T1"], ["Kd", "Kd"])
    assert float(same) > 0
    diff_target = losses.within_target_ranking_loss(pred, target, mask, ["T1", "T2"], ["Kd", "Kd"])
    assert float(diff_target) == 0.0
    diff_assay = losses.within_target_ranking_loss(pred, target, mask, ["T1", "T1"], ["Kd", "IC50"])
    assert float(diff_assay) == 0.0


def test_ranking_loss_is_zero_for_a_correct_order():
    pred = torch.tensor([2.0, 1.0])
    target = torch.tensor([2.0, 1.0])
    out = losses.within_target_ranking_loss(
        pred, target, torch.ones(2), ["T", "T"], ["Kd", "Kd"]
    )
    assert float(out) == pytest.approx(0.0)


def test_regression_metrics_on_a_known_case():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.5, 2.5, 3.5, 4.5])
    m = metrics.regression_metrics(y, p)
    assert m["mae"] == pytest.approx(0.5)
    assert m["rmse"] == pytest.approx(0.5)
    assert m["bias"] == pytest.approx(0.5)
    assert m["pearson_r"] == pytest.approx(1.0)
    assert m["spearman_r"] == pytest.approx(1.0)


def test_grouped_bootstrap_is_wider_than_a_row_bootstrap_when_groups_repeat():
    rng = np.random.default_rng(0)
    # 10 proteins x 10 measurements each, with a per-protein prediction bias:
    # the errors are correlated *within* a protein, which is the situation a
    # row bootstrap gets wrong.
    group_means = rng.normal(size=10) * 2
    group_bias = rng.normal(size=10) * 1.5
    y, p, g = [], [], []
    for i, mu in enumerate(group_means):
        for _ in range(10):
            yi = mu + rng.normal(scale=0.05)
            y.append(yi)
            p.append(yi + group_bias[i] + rng.normal(scale=0.05))
            g.append(f"P{i}")
    y, p = np.asarray(y), np.asarray(p)

    clustered = metrics.grouped_bootstrap(
        {"true": y, "pred": p}, g, metrics.METRIC_FUNCS["mae"], n_resamples=400, seed=1
    )
    by_row = metrics.grouped_bootstrap(
        {"true": y, "pred": p}, [str(i) for i in range(len(y))],
        metrics.METRIC_FUNCS["mae"], n_resamples=400, seed=1,
    )
    assert (clustered.upper - clustered.lower) > (by_row.upper - by_row.lower)
    assert clustered.n_groups == 10


def test_paired_difference_detects_a_real_improvement_and_a_tie():
    rng = np.random.default_rng(2)
    y = rng.normal(size=120) * 2
    good = y + rng.normal(scale=0.3, size=120)
    bad = y + rng.normal(scale=1.2, size=120)
    groups = [f"G{i // 3}" for i in range(120)]

    better = metrics.paired_difference(y, bad, good, groups, metric="mae", n_resamples=400)
    assert better["delta_mae"] < 0
    assert better["ci_excludes_zero"] == 1.0

    tie = metrics.paired_difference(y, good, good.copy(), groups, metric="mae", n_resamples=400)
    assert tie["delta_mae"] == pytest.approx(0.0)
    assert tie["ci_excludes_zero"] == 0.0


def test_permutation_test_rejects_a_random_predictor():
    rng = np.random.default_rng(3)
    y = rng.normal(size=60)
    noise = rng.normal(size=60)
    out = metrics.permutation_test(y, noise, n_permutations=300)
    assert out["p_permutation"] > 0.05
    signal = metrics.permutation_test(y, y + rng.normal(scale=0.1, size=60), n_permutations=300)
    assert signal["p_permutation"] < 0.05


def test_benjamini_hochberg_is_monotone_and_counts_significant():
    out = metrics.benjamini_hochberg([0.001, 0.01, 0.2, 0.9], alpha=0.05)
    q = out["q_values"]
    assert all(q[i] <= q[i + 1] + 1e-12 for i in range(len(q) - 1))
    assert out["n_significant"] == 2


def test_per_target_ranking_needs_enough_systems_per_target():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.0, 2.0, 3.0, 4.0])
    two_per = metrics.per_target_ranking(y, p, ["A", "A", "B", "B"])
    assert two_per["n_targets_scored"] == 0, "2 systems per target is too few for a rank"
    four = metrics.per_target_ranking(y, p, ["A", "A", "A", "A"])
    assert four["n_targets_scored"] == 1
    assert four["per_target_spearman_mean"] == pytest.approx(1.0)


def test_calibration_coverage_of_a_correct_gaussian():
    rng = np.random.default_rng(5)
    y = rng.normal(size=4000)
    out = metrics.calibration_coverage(y, np.zeros(4000), np.ones(4000), level=0.95)
    assert out["empirical_coverage"] == pytest.approx(0.95, abs=0.02)


def test_bootstrap_refuses_a_ci_it_cannot_compute():
    """A single group must give NaN and a status, never a zero-width interval."""
    rng = np.random.default_rng(0)
    y = rng.normal(size=20)
    p = y + rng.normal(scale=0.4, size=20)

    one_group = metrics.bootstrap_metrics(y, p, ["G"] * 20, metrics=("mae",), n_resamples=100)
    assert np.isnan(one_group["mae_ci_low"]) and np.isnan(one_group["mae_ci_high"])
    assert one_group["mae_ci_status"] == "too_few_groups:1"
    assert np.isfinite(one_group["mae_value"]), "the point estimate is still reported"

    enough = metrics.bootstrap_metrics(
        y, p, [f"G{i // 2}" for i in range(20)], metrics=("mae",), n_resamples=300
    )
    assert enough["mae_ci_status"] == "ok"
    assert enough["mae_ci_high"] > enough["mae_ci_low"]


def test_paired_difference_claims_nothing_without_enough_groups():
    rng = np.random.default_rng(1)
    y = rng.normal(size=30)
    good = y + rng.normal(scale=0.1, size=30)
    bad = y + rng.normal(scale=2.0, size=30)
    out = metrics.paired_difference(y, bad, good, ["ONE"] * 30, metric="mae", n_resamples=100)
    assert out["ci_status"] == "too_few_groups:1"
    assert out["ci_excludes_zero"] == 0.0, "no claim may be made without a usable interval"
    assert out["delta_mae"] < 0, "the point estimate is still reported"
