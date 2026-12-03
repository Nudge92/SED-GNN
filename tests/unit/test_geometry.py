"""Geometry: invariance, hand-calculated contacts, PBC, ligand displacement."""

from __future__ import annotations

import numpy as np
import pytest

from sedgnn.features import geometry as geo


def _random_rotation(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def test_pairwise_distances_are_rigid_transformation_invariant():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(12, 3)) * 5
    b = rng.normal(size=(7, 3)) * 5
    d0 = geo.pairwise_distances(a, b)
    rot = _random_rotation(2)
    shift = np.array([13.0, -4.0, 2.5])
    d1 = geo.pairwise_distances(a @ rot.T + shift, b @ rot.T + shift)
    assert np.allclose(d0, d1, atol=1e-9)


def test_pairwise_distances_are_permutation_covariant():
    rng = np.random.default_rng(3)
    a = rng.normal(size=(6, 3))
    b = rng.normal(size=(4, 3))
    perm = rng.permutation(6)
    d0 = geo.pairwise_distances(a, b)
    d1 = geo.pairwise_distances(a[perm], b)
    assert np.allclose(d0[perm], d1, atol=1e-12)


def test_contact_count_hand_calculated():
    # protein atoms on a line at x = 0, 4, 10; ligand atom at the origin.
    prot = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    lig = np.array([[0.0, 0.0, 0.0]])
    d = geo.pairwise_distances(prot, lig)
    assert d.ravel().tolist() == [0.0, 4.0, 10.0]
    assert int((d <= 4.5).sum()) == 2
    assert int((d <= 3.9).sum()) == 1
    assert int((d <= 10.0).sum()) == 3


def test_contact_occupancy_hand_calculated():
    # five frames; the pair is within 4.5 A in exactly three of them.
    distances = np.array([3.0, 4.0, 4.4, 4.6, 9.0])
    occupancy = float((distances <= 4.5).mean())
    assert occupancy == pytest.approx(0.6)


def test_minimum_image_and_unwrap_prevent_a_false_escape():
    box = np.array([20.0, 20.0, 20.0])
    protein = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [1.0, 2.0, 1.0]])
    # the ligand is 2 A from the protein but was wrapped to the far edge
    ligand_true = np.array([[-1.0, 1.0, 1.0]])
    ligand_wrapped = np.mod(ligand_true, box)

    coords_wrapped = np.vstack([protein, ligand_wrapped])
    naive = geo.pairwise_distances(coords_wrapped[:3], coords_wrapped[3:], None).min()
    assert naive > 15.0, "a wrapped frame must look wrong without the minimum image"

    unwrapped = geo.unwrap_about(coords_wrapped, [0, 1, 2], box)
    fixed = geo.pairwise_distances(unwrapped[:3], unwrapped[3:], None).min()
    assert fixed == pytest.approx(2.0, abs=1e-6)


def test_superposition_aligns_protein_and_carries_the_ligand():
    rng = np.random.default_rng(5)
    protein = rng.normal(size=(20, 3)) * 4
    ligand = rng.normal(size=(5, 3)) + np.array([8.0, 0.0, 0.0])
    reference = np.vstack([protein, ligand])

    rot = _random_rotation(7)
    shift = np.array([-30.0, 12.0, 4.0])
    moved_frame = reference @ rot.T + shift

    aligned, _, rmsd_align = geo.superpose_on(moved_frame, reference, range(20))
    assert rmsd_align == pytest.approx(0.0, abs=1e-6)
    # the ligand follows the protein's transform and lands back on the reference
    assert geo.rmsd(aligned[20:], reference[20:]) == pytest.approx(0.0, abs=1e-6)


def test_ligand_displacement_is_measured_after_protein_alignment():
    rng = np.random.default_rng(11)
    protein = rng.normal(size=(15, 3)) * 3
    ligand = np.zeros((4, 3))
    reference = np.vstack([protein, ligand])

    # rigid-body motion of the whole complex plus a real 1.5 A ligand shift
    shift_vec = np.array([1.5, 0.0, 0.0])
    frame = np.vstack([protein, ligand + shift_vec])
    rot = _random_rotation(13)
    frame = frame @ rot.T + np.array([50.0, -20.0, 7.0])

    aligned, _, _ = geo.superpose_on(frame, reference, range(15))
    displacement = np.linalg.norm(aligned[15:].mean(axis=0) - reference[15:].mean(axis=0))
    assert displacement == pytest.approx(1.5, abs=1e-6)


def test_symmetry_aware_rmsd_uses_the_best_mapping():
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    swapped = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    plain = geo.rmsd(swapped, reference)
    assert plain == pytest.approx(1.0)
    best, used = geo.symmetry_aware_rmsd(swapped, reference, [(0, 1), (1, 0)])
    assert used is True
    assert best == pytest.approx(0.0, abs=1e-12)


def test_hbond_requires_the_angle_when_hydrogens_exist():
    donor = np.array([[0.0, 0.0, 0.0]])
    acceptor = np.array([[3.0, 0.0, 0.0]])
    # hydrogen on the D->A line: the D-H...A angle is 180 degrees
    good_h = np.array([[1.0, 0.0, 0.0]])
    mask, used_h = geo.hbond_mask(donor, good_h, acceptor)
    assert used_h is True and bool(mask[0, 0])

    # hydrogen pointing away: distance still fine, geometry is not
    bad_h = np.array([[-1.0, 0.0, 0.0]])
    mask2, used_h2 = geo.hbond_mask(donor, bad_h, acceptor)
    assert used_h2 is True and not bool(mask2[0, 0])

    # without hydrogens the function must say so instead of claiming an H-bond
    mask3, used_h3 = geo.hbond_mask(donor, None, acceptor)
    assert used_h3 is False and bool(mask3[0, 0])


def test_quantile_summary_reports_missing_not_zero():
    out = geo.quantile_summary(np.array([np.nan, np.nan]), "x")
    assert out["x_n"] == 0.0
    assert np.isnan(out["x_mean"])
    one = geo.quantile_summary(np.array([2.0]), "x")
    assert one["x_mean"] == 2.0
    assert np.isnan(one["x_std"]), "a single sample has no standard deviation"


def test_circular_statistics_on_wrapped_angles():
    angles = np.array([-np.pi + 0.01, np.pi - 0.01])
    s, c, r = geo.circular_stats(angles)
    # the arithmetic mean would be ~0; the circular mean points at pi
    assert c == pytest.approx(-1.0, abs=1e-3)
    assert abs(s) < 1e-2
    assert r == pytest.approx(1.0, abs=1e-2)
