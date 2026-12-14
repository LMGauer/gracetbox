"""Time-series analysis: polynomial and seasonal models."""

from .modeling import (
    ac_as2a_phi,
    model_poly1,
    model_poly1_n_1sin,
    model_poly1_n_2sins,
    model_poly2,
    model_poly2_n_1sin,
    model_poly2_n_2sins,
    model_poly3_n_2sins,
)

__all__ = [
    "ac_as2a_phi",
    "model_poly1",
    "model_poly1_n_1sin",
    "model_poly1_n_2sins",
    "model_poly2",
    "model_poly2_n_1sin",
    "model_poly2_n_2sins",
    "model_poly3_n_2sins",
]
