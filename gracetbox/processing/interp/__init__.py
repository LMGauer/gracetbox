"""Temporal gap filling of missing monthly solutions (parametric model, M-SSA)."""

from .interpolation_mssa import interp_mssa
from .interpolation_sin import interp_sin

__all__ = ["interp_sin", "interp_mssa"]
