"""Protein sequence features for the protein-only baseline.

The protein-only baseline exists to measure how much of a score is explained by
"which protein is this" alone. If it does nearly as well as the full model, the
full model is mostly memorising targets.
"""

from __future__ import annotations

import numpy as np

AA_ORDER = tuple("ACDEFGHIKLMNPQRSTVWY")

# Kyte-Doolittle hydropathy, used only as a coarse composition summary.
KD_HYDROPATHY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
CHARGED = set("DEKR")
AROMATIC = set("FWY")


def sequence_features(sequence: str) -> dict[str, float]:
    seq = "".join(str(sequence).split()).upper()
    n = len(seq)
    out: dict[str, float] = {"prot_length": float(n)}
    if n == 0:
        for aa in AA_ORDER:
            out[f"prot_frac_{aa}"] = np.nan
        out["prot_mean_hydropathy"] = np.nan
        out["prot_frac_charged"] = np.nan
        out["prot_frac_aromatic"] = np.nan
        out["prot_frac_unknown"] = np.nan
        return out
    counts = {aa: seq.count(aa) for aa in AA_ORDER}
    for aa in AA_ORDER:
        out[f"prot_frac_{aa}"] = counts[aa] / n
    known = sum(counts.values())
    out["prot_frac_unknown"] = (n - known) / n
    out["prot_mean_hydropathy"] = (
        float(np.sum([KD_HYDROPATHY[aa] * counts[aa] for aa in AA_ORDER]) / max(1, known))
    )
    out["prot_frac_charged"] = sum(counts[aa] for aa in AA_ORDER if aa in CHARGED) / n
    out["prot_frac_aromatic"] = sum(counts[aa] for aa in AA_ORDER if aa in AROMATIC) / n
    return out
