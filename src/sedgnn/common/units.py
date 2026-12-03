"""Unit handling and affinity conversions.

Canonical internal units (AGENTS.md section 4):
    length      angstrom (A)
    energy      kcal/mol
    concentration   molar (M)

Every conversion is explicit. Nothing here silently guesses a unit; an unknown
unit raises. Temperature is never imputed: callers that need a temperature must
pass one and are responsible for labelling an assumed value.
"""

from __future__ import annotations

import math
import re
from typing import Final

# Gas constant in the project's canonical energy unit (AGENTS.md section 4).
R_KCAL_PER_MOL_K: Final[float] = 0.001987204
# Only used when a caller explicitly asks for the "assumed standard" conversion.
STANDARD_TEMPERATURE_K: Final[float] = 298.15

KJ_PER_KCAL: Final[float] = 4.184
ANGSTROM_PER_NM: Final[float] = 10.0

# Concentration prefixes -> multiplier to reach molar.
_CONC_FACTORS: Final[dict[str, float]] = {
    "m": 1.0,
    "M": 1.0,
    "mol/l": 1.0,
    "molar": 1.0,
    "mm": 1e-3,
    "um": 1e-6,
    "µm": 1e-6,
    "μm": 1e-6,
    "nm": 1e-9,
    "pm": 1e-12,
    "fm": 1e-15,
}

_ENERGY_FACTORS_TO_KCAL: Final[dict[str, float]] = {
    "kcal/mol": 1.0,
    "kcal mol-1": 1.0,
    "kcal": 1.0,
    "kj/mol": 1.0 / KJ_PER_KCAL,
    "kj mol-1": 1.0 / KJ_PER_KCAL,
    "kj": 1.0 / KJ_PER_KCAL,
}

_LENGTH_FACTORS_TO_ANGSTROM: Final[dict[str, float]] = {
    "a": 1.0,
    "ang": 1.0,
    "angstrom": 1.0,
    "å": 1.0,
    "nm": ANGSTROM_PER_NM,
    "pm": 0.01,
}


class UnitError(ValueError):
    """Raised when a unit string cannot be interpreted."""


def _norm(unit: str) -> str:
    return unit.strip().lower().replace(" ", "")


def concentration_to_molar(value: float, unit: str) -> float:
    """Convert a concentration to molar.

    'M' and 'm' both mean molar here (PDBbind/BindingDB write 'mM', 'uM', 'nM'
    with a case-significant prefix, and a bare 'M'/'m' is always molar). The
    millimolar case is therefore spelled 'mM'/'mm' and never a bare 'm'.
    """
    u = unit.strip().replace(" ", "")
    if u in ("M", "m"):
        factor = 1.0
    else:
        key = u.lower()
        if key not in _CONC_FACTORS:
            raise UnitError(f"unknown concentration unit: {unit!r}")
        factor = _CONC_FACTORS[key]
    if value <= 0:
        raise UnitError(f"nonpositive concentration rejected: {value} {unit}")
    return float(value) * factor


def p_from_concentration(value_molar: float) -> float:
    """pX = -log10(concentration in M). 1 nM -> 9.0."""
    if value_molar <= 0:
        raise UnitError(f"nonpositive concentration rejected: {value_molar}")
    return -math.log10(value_molar)


def concentration_from_p(p_value: float) -> float:
    """Inverse of :func:`p_from_concentration`; returns molar."""
    return 10.0 ** (-float(p_value))


def energy_to_kcal_per_mol(value: float, unit: str) -> float:
    key = _norm(unit)
    if key not in _ENERGY_FACTORS_TO_KCAL:
        raise UnitError(f"unknown energy unit: {unit!r}")
    return float(value) * _ENERGY_FACTORS_TO_KCAL[key]


def length_to_angstrom(value: float, unit: str) -> float:
    key = _norm(unit)
    if key not in _LENGTH_FACTORS_TO_ANGSTROM:
        raise UnitError(f"unknown length unit: {unit!r}")
    return float(value) * _LENGTH_FACTORS_TO_ANGSTROM[key]


def standard_delta_g(kd_molar: float, temperature_k: float) -> float:
    """Standard binding free energy proxy, RT ln(Kd / 1 M), in kcal/mol.

    The temperature must be supplied by the caller. This function does not
    default to 298.15 K: see AGENTS.md section 4 on labelling assumed values.
    """
    if kd_molar <= 0:
        raise UnitError(f"nonpositive Kd rejected: {kd_molar}")
    if temperature_k is None or not (temperature_k > 0):
        raise UnitError(f"temperature must be positive kelvin, got {temperature_k!r}")
    return R_KCAL_PER_MOL_K * float(temperature_k) * math.log(kd_molar / 1.0)


#: Relations PDBbind and BindingDB actually write, mapped onto the project's
#: four-symbol vocabulary. '<=' and '>=' lose the inclusive boundary, which is
#: the conservative direction to lose it in.
_CONCENTRATION_RELATION: Final[dict[str, str]] = {
    "=": "=",
    "==": "=",
    "~": "~",
    "<": "<",
    "<=": "<",
    ">": ">",
    ">=": ">",
}


def flip_relation(relation: str) -> str:
    """Relation for a negated-log quantity.

    pX = -log10(X) is monotonically DECREASING in X, so an inequality about a
    concentration becomes the opposite inequality about its p-value:
    ``Kd > 10 mM`` (a weak binder) means ``pKd < 2``. Storing the concentration
    relation next to a p-value was a real bug: every censored record in the
    table pointed the wrong way.
    """
    return {"<": ">", ">": "<", "=": "=", "~": "~"}[relation]


_AFFINITY_RE = re.compile(
    r"^(?P<kind>Kd|Ki|IC50|EC50|Ka)\s*(?P<rel>[<>~=]=?)\s*"
    r"(?P<value>[0-9]*\.?[0-9]+)\s*(?P<unit>[a-zA-Zµμ]+)\s*$"
)

#: PDBbind-style measurement kind -> project endpoint name.
ENDPOINT_FOR_KIND: Final[dict[str, str]] = {
    "Kd": "pKd",
    "Ki": "pKi",
    "IC50": "pIC50",
}


def parse_affinity_token(token: str) -> dict[str, object]:
    """Parse a PDBbind-style affinity token such as ``Kd=10.1mM``.

    Returns a dict with ``kind``, ``relation``, ``value``, ``unit``,
    ``value_molar``, ``endpoint`` and ``p_value``. Raises :class:`UnitError`
    for anything it cannot parse exactly; guessing is not allowed.
    """
    m = _AFFINITY_RE.match(token.strip())
    if m is None:
        raise UnitError(f"unparseable affinity token: {token!r}")
    kind = m.group("kind")
    relation = _CONCENTRATION_RELATION.get(m.group("rel"))
    if relation is None:
        raise UnitError(f"unsupported relation {m.group('rel')!r} in {token!r}")
    value = float(m.group("value"))
    unit = m.group("unit")
    if kind == "Ka":
        raise UnitError(f"association constant not supported: {token!r}")
    endpoint = ENDPOINT_FOR_KIND.get(kind)
    if endpoint is None:
        raise UnitError(f"unsupported measurement kind {kind!r} in {token!r}")
    value_molar = concentration_to_molar(value, unit)
    return {
        "kind": kind,
        # relation as written, i.e. about the CONCENTRATION
        "relation": relation,
        # relation that applies to the p-value, which is the negative log of it
        "p_relation": flip_relation(relation),
        "value": value,
        "unit": unit,
        "value_molar": value_molar,
        "endpoint": endpoint,
        "p_value": p_from_concentration(value_molar),
        "raw": token.strip(),
    }
