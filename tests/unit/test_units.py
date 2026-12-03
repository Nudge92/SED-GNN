"""Unit conversions and the pKd sign convention (AGENTS.md section 9)."""

from __future__ import annotations

import math

import pytest

from sedgnn.common import units


def test_concentration_prefixes():
    assert units.concentration_to_molar(1.0, "M") == pytest.approx(1.0)
    assert units.concentration_to_molar(1.0, "mM") == pytest.approx(1e-3)
    assert units.concentration_to_molar(1.0, "uM") == pytest.approx(1e-6)
    assert units.concentration_to_molar(1.0, "µM") == pytest.approx(1e-6)
    assert units.concentration_to_molar(1.0, "nM") == pytest.approx(1e-9)
    assert units.concentration_to_molar(1.0, "pM") == pytest.approx(1e-12)


def test_bare_m_is_molar_not_millimolar():
    # PDBbind writes 'Kd=10mM' for millimolar and 'Kd=10M' would be molar.
    assert units.concentration_to_molar(10.0, "M") == pytest.approx(10.0)
    assert units.concentration_to_molar(10.0, "mM") == pytest.approx(1e-2)


def test_nonpositive_concentration_rejected():
    with pytest.raises(units.UnitError):
        units.concentration_to_molar(0.0, "nM")
    with pytest.raises(units.UnitError):
        units.concentration_to_molar(-1.0, "nM")


def test_unknown_unit_raises_rather_than_guessing():
    with pytest.raises(units.UnitError):
        units.concentration_to_molar(1.0, "millimolar-ish")
    with pytest.raises(units.UnitError):
        units.energy_to_kcal_per_mol(1.0, "hartree")
    with pytest.raises(units.UnitError):
        units.length_to_angstrom(1.0, "furlong")


def test_pkd_sign_one_nanomolar_is_nine():
    assert units.p_from_concentration(1e-9) == pytest.approx(9.0)
    assert units.p_from_concentration(1e-6) == pytest.approx(6.0)
    # round trip
    assert units.concentration_from_p(9.0) == pytest.approx(1e-9)


def test_energy_and_length_conversions():
    assert units.energy_to_kcal_per_mol(4.184, "kJ/mol") == pytest.approx(1.0)
    assert units.energy_to_kcal_per_mol(1.0, "kcal/mol") == pytest.approx(1.0)
    assert units.length_to_angstrom(1.0, "nm") == pytest.approx(10.0)
    assert units.length_to_angstrom(1.0, "A") == pytest.approx(1.0)


def test_standard_delta_g_requires_temperature():
    dg = units.standard_delta_g(1e-9, 298.15)
    # 1 nM at 298.15 K is about -12.3 kcal/mol
    assert dg == pytest.approx(-12.27, abs=0.05)
    assert dg < 0
    with pytest.raises(units.UnitError):
        units.standard_delta_g(1e-9, None)  # type: ignore[arg-type]
    with pytest.raises(units.UnitError):
        units.standard_delta_g(1e-9, 0.0)


def test_delta_g_uses_the_documented_gas_constant():
    assert units.R_KCAL_PER_MOL_K == 0.001987204
    kd, t = 1e-6, 310.0
    assert units.standard_delta_g(kd, t) == pytest.approx(
        units.R_KCAL_PER_MOL_K * t * math.log(kd)
    )


def test_affinity_token_parsing():
    got = units.parse_affinity_token("Kd=10.1mM")
    assert got["endpoint"] == "pKd"
    assert got["relation"] == "="
    assert got["value_molar"] == pytest.approx(1.01e-2)
    assert got["p_value"] == pytest.approx(1.9957, abs=1e-3)

    ki = units.parse_affinity_token("Ki=2nM")
    assert ki["endpoint"] == "pKi"
    assert ki["p_value"] == pytest.approx(8.699, abs=1e-3)

    censored = units.parse_affinity_token("IC50>100uM")
    assert censored["endpoint"] == "pIC50"
    assert censored["relation"] == ">"


def test_affinity_token_rejects_unsupported():
    with pytest.raises(units.UnitError):
        units.parse_affinity_token("Ka=1e6 1/M")
    with pytest.raises(units.UnitError):
        units.parse_affinity_token("not an affinity")


def test_relation_flips_for_a_negated_log_quantity():
    """Regression guard: a censored record must not point the wrong way.

    pX = -log10(X) decreases in X, so an inequality about a concentration
    reverses for the p-value. Storing the concentration relation beside a
    p-value made every censored row in the table wrong.
    """
    assert units.flip_relation("<") == ">"
    assert units.flip_relation(">") == "<"
    assert units.flip_relation("=") == "="
    assert units.flip_relation("~") == "~"

    weak = units.parse_affinity_token("Kd>10mM")
    assert weak["relation"] == ">", "the concentration relation is kept as written"
    assert weak["p_relation"] == "<", "a weak binder has a pKd BELOW the stated value"
    assert weak["p_value"] == pytest.approx(2.0)

    strong = units.parse_affinity_token("Ki<=2nM")
    assert strong["relation"] == "<"
    assert strong["p_relation"] == ">", "a strong binder has a pKi ABOVE the stated value"
    assert strong["p_value"] == pytest.approx(8.699, abs=1e-3)


def test_inclusive_relations_are_accepted_and_narrowed():
    """PDBbind writes '<=' and '>='; refusing them loses real rows."""
    for token, expected in (("Kd<=1nM", "<"), ("Kd>=1nM", ">"), ("Ki==1nM", "=")):
        assert units.parse_affinity_token(token)["relation"] == expected


def test_raw_token_is_retained_for_traceability():
    got = units.parse_affinity_token("  Kd=10.1mM ")
    assert got["raw"] == "Kd=10.1mM"
