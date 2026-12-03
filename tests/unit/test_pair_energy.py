"""Lennard-Jones / Coulomb values and missing-parameter behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from sedgnn.features import pair_energy as pe


def _params(verified: bool = True) -> pe.ForceFieldParameters:
    return pe.ForceFieldParameters(
        epsilon={"CT": 0.1094, "OW": 0.1521},
        sigma={"CT": 3.3997, "OW": 3.1507},
        source="test_fixture_parameters",
        verified=verified,
    )


def test_lennard_jones_is_zero_at_sigma_and_minimum_at_the_well():
    eps, sigma = 0.2, 3.5
    assert pe.lennard_jones(sigma, eps, sigma) == pytest.approx(0.0, abs=1e-12)
    r_min = sigma * 2 ** (1 / 6)
    assert pe.lennard_jones(r_min, eps, sigma) == pytest.approx(-eps, rel=1e-9)
    # repulsive inside sigma, attractive outside
    assert pe.lennard_jones(sigma * 0.9, eps, sigma) > 0
    assert pe.lennard_jones(sigma * 1.5, eps, sigma) < 0


def test_lennard_jones_known_value():
    # 4*0.25*((3/6)^12 - (3/6)^6) = 1.0*(2^-12 - 2^-6)
    got = pe.lennard_jones(6.0, 0.25, 3.0)
    assert got == pytest.approx(2.0**-12 - 2.0**-6, rel=1e-12)


def test_coulomb_known_value_and_scaling():
    # two unit positive charges 10 A apart in vacuum
    assert pe.coulomb(10.0, 1.0, 1.0) == pytest.approx(pe.COULOMB_CONSTANT / 10.0, rel=1e-12)
    # opposite charges attract
    assert pe.coulomb(10.0, 1.0, -1.0) < 0
    # a dielectric of 4 divides the magnitude by 4
    assert pe.coulomb(10.0, 1.0, 1.0, dielectric=4.0) == pytest.approx(
        pe.COULOMB_CONSTANT / 40.0, rel=1e-12
    )


def test_undefined_at_zero_distance():
    with pytest.raises(ValueError):
        pe.lennard_jones(0.0, 0.1, 3.0)
    with pytest.raises(ValueError):
        pe.coulomb(0.0, 1.0, 1.0)


def test_missing_parameter_raises_instead_of_substituting():
    params = _params()
    with pytest.raises(pe.MissingParameterError):
        params.mix("CT", "ZN_NOT_PARAMETERISED")


def test_unverified_parameters_are_refused():
    params = _params(verified=False)
    with pytest.raises(pe.MissingParameterError):
        params.mix("CT", "CT")


def test_lorentz_berthelot_mixing():
    params = _params()
    eps, sig = params.mix("CT", "OW")
    assert eps == pytest.approx(np.sqrt(0.1094 * 0.1521))
    assert sig == pytest.approx(0.5 * (3.3997 + 3.1507))


def test_geometric_mixing_differs_and_is_opt_in():
    lb = _params()
    geom = pe.ForceFieldParameters(
        epsilon=lb.epsilon, sigma=lb.sigma, source=lb.source, verified=True, mixing_rule="geometric"
    )
    assert lb.mix("CT", "OW")[1] != pytest.approx(geom.mix("CT", "OW")[1])


def test_exclusions_and_14_scaling_are_respected():
    params = _params()
    params.exclusions.add((0, 1))
    params.pairs_14.add((0, 2))
    coords = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
    out = pe.cross_interface_pair_energies(
        coords,
        ["CT", "CT", "CT"],
        [1.0, -1.0, 1.0],
        [(0, 1), (0, 2)],
        params,
    )
    assert out["lj"][0] == 0.0 and out["coulomb"][0] == 0.0, "excluded pair must contribute nothing"
    full = pe.coulomb(8.0, 1.0, 1.0)
    assert out["coulomb"][1] == pytest.approx(full * params.scale_14_coulomb)


def test_output_is_labelled_a_proxy_not_a_decomposition():
    params = _params()
    coords = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    out = pe.cross_interface_pair_energies(coords, ["CT", "OW"], [0.1, -0.2], [(0, 1)], params)
    label = str(out["_definition"][0])
    assert "not PME" in label and "not an MM-PBSA decomposition" in label


def test_residue_sums_add_up():
    params = _params()
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    out = pe.cross_interface_pair_energies(
        coords, ["CT", "CT", "OW"], [0.2, 0.2, -0.4], [(0, 2), (1, 2)], params
    )
    sums = pe.residue_pair_sums(out, {0: 10, 1: 10})
    assert sums[10]["n_pairs"] == 2.0
    assert sums[10]["total"] == pytest.approx(out["total"].sum())


def test_minimum_image_used_for_pair_energies():
    params = _params()
    box = np.array([10.0, 10.0, 10.0])
    coords = np.array([[0.5, 0.0, 0.0], [9.5, 0.0, 0.0]])  # 1 A apart across the boundary
    out = pe.cross_interface_pair_energies(
        coords, ["CT", "CT"], [1.0, 1.0], [(0, 1)], params, box=box
    )
    assert out["r"][0] == pytest.approx(1.0)
