"""Selection of the uncertainty propagation method and Monte Carlo draws.

The method (``"mc"``, ``"approx"`` or ``"none"``) and the number of
realisations can be set per call or globally with the
``GRACETBOX_UNCERTAINTY_METHOD`` and ``GRACETBOX_N_MC`` environment
variables.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable
from typing import Literal, get_args

import numpy as np

# Shared across every uncertainty propagation step (DDK filtering, SH -> grid conversion).
UNCERTAINTY_METHOD_ENV = "GRACETBOX_UNCERTAINTY_METHOD"
N_MC_ENV = "GRACETBOX_N_MC"

# 'mc': Monte Carlo (accurate, expensive, n_mc realizations).
# 'approx': first-order linear approximation (fast, no random draws, less accurate).
# 'none': uncertainty propagation disabled (sigma is set to zero).
UncertaintyMethod = Literal["mc", "approx", "none"]


def validate_uncertainty_method(method: str) -> UncertaintyMethod:
    """Normalize and validate a method string against UncertaintyMethod."""
    normalized = method.strip().lower()
    if normalized not in get_args(UncertaintyMethod):
        raise ValueError(
            f"Unsupported uncertainty method: {method!r}. Expected one of {get_args(UncertaintyMethod)}"
        )
    return normalized  # type: ignore[return-value]


def resolve_uncertainty_method(
    method: str, n_mc: int | None
) -> tuple[UncertaintyMethod, int | None]:
    """Resolve (method, n_mc) from function args, honoring env overrides only on the default 'mc'.

    Meant to be called once per outer call (not per pixel/date). If n_mc is None,
    Monte Carlo uses adaptive convergence up to its configured maximum. Raises
    ValueError if the resolved method is not one of the UncertaintyMethod values.
    """
    method = method.strip().lower()

    if method == "mc":
        env_method = os.environ.get(UNCERTAINTY_METHOD_ENV, "").strip().lower()
        if env_method:
            method = env_method

        env_n_mc = os.environ.get(N_MC_ENV, "").strip()
        if env_n_mc:
            with contextlib.suppress(ValueError):
                n_mc = max(0, int(env_n_mc))

    return validate_uncertainty_method(method), n_mc


def propagate_uncertainty_mc(
    mean: np.ndarray,
    sigma: np.ndarray,
    n_mc: int | None,
    transform: Callable[[np.ndarray], np.ndarray],
    rng: np.random.Generator | None = None,
    max_iterations: int = 500,
    convergence_tolerance: float = 1e-3,
    convergence_window: int = 5,
    extra_iterations: int = 20,
) -> np.ndarray:
    """Monte Carlo uncertainty propagation.

    Draws Gaussian realizations around `mean` (scale=`sigma`), applies `transform`
    to each, and returns the empirical standard deviation across realizations.

    If `n_mc` is None, sampling stops after the dispersion has changed by less than
    `convergence_tolerance` for `convergence_window` consecutive iterations, then
    continues for `extra_iterations` samples. Sampling is always capped at
    `max_iterations`.

    Realizations are evaluated serially here. Higher-level collection operations
    parallelize independent dates instead.
    """
    if rng is None:
        rng = np.random.default_rng()
    if n_mc is not None and n_mc < 1:
        raise ValueError("n_mc must be >= 1 when specified")
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")
    if convergence_tolerance <= 0:
        raise ValueError("convergence_tolerance must be > 0")
    if convergence_window < 1:
        raise ValueError("convergence_window must be >= 1")
    if extra_iterations < 0:
        raise ValueError("extra_iterations must be >= 0")
    target_iterations = (
        min(n_mc, max_iterations) if n_mc is not None else max_iterations
    )
    if target_iterations == 1:
        deterministic = np.asarray(transform(mean))
        return np.zeros_like(deterministic, dtype=float)
    if not np.any(sigma):
        deterministic = np.asarray(transform(mean))
        return np.zeros_like(deterministic, dtype=float)

    first_sample = np.asarray(
        transform(mean + rng.normal(loc=0.0, scale=sigma)), dtype=float
    )
    sample_mean = first_sample.copy()
    sum_squared_deviation = np.zeros_like(first_sample)
    previous_dispersion = np.zeros_like(first_sample)
    stable_iterations = 0
    convergence_iteration: int | None = None

    # Welford's online algorithm avoids keeping all n_mc grids in memory.
    for sample_index in range(1, target_iterations):
        sample = np.asarray(
            transform(mean + rng.normal(loc=0.0, scale=sigma)),
            dtype=float,
        )
        delta = sample - sample_mean
        sample_mean += delta / (sample_index + 1)
        sum_squared_deviation += delta * (sample - sample_mean)

        dispersion = np.sqrt(sum_squared_deviation / (sample_index + 1))
        if n_mc is None and sample_index + 1 >= convergence_window + 1:
            scale = max(float(np.linalg.norm(dispersion)), np.finfo(float).eps)
            relative_change = (
                float(np.linalg.norm(dispersion - previous_dispersion)) / scale
            )
            if relative_change <= convergence_tolerance:
                stable_iterations += 1
            else:
                stable_iterations = 0
            if (
                stable_iterations >= convergence_window
                and convergence_iteration is None
            ):
                convergence_iteration = sample_index + 1
            previous_dispersion = dispersion
            if (
                convergence_iteration is not None
                and sample_index + 1 >= convergence_iteration + extra_iterations
            ):
                break

    sample_count = sample_index + 1
    return np.sqrt(sum_squared_deviation / sample_count)
