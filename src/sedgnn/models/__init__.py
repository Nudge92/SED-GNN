"""Models: tabular baselines first, then the static GNN and the dynamic teacher."""

from .baselines import ModelSpec, build_design_matrix, default_roster, fit_model

__all__ = ["ModelSpec", "build_design_matrix", "default_roster", "fit_model"]
