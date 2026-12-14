"""Isotropic Gaussian filter in the spherical-harmonic domain."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import numpy as np
import pandas as pda

if TYPE_CHECKING:
    from ... import GRACECollectionSH

_a = 6371.0


def gaussian_filter(r: float, lmax: int) -> np.ndarray:
    """Compute the isotropic Gaussian smoothing weights per spherical-harmonic degree.

    The weights are built by the standard recurrence relation from the
    smoothing radius ``r`` and the Earth radius constant (``_a = 6371.0``).

    Parameters
    ----------
    r : float
        Gaussian smoothing radius, in the same unit as ``_a`` (kilometres).
    lmax : int
        Maximum spherical-harmonic degree for which a weight is returned.

    Returns
    -------
    numpy.ndarray
        Array of length ``lmax + 1`` with the weight for each degree from 0 to
        ``lmax``.
    """
    b = np.log(2) / (1 - np.cos(r / _a))
    W = [
        1.0,
        (1 + np.exp(-2 * b)) / (1 - np.exp(-2 * b)) - 1 / b,
    ]
    for deg in range(2, lmax + 1):
        W.append(-(2 * deg - 1) / b * W[-1] + W[-2])
    return np.array(W, dtype=float)


@overload
def apply_gaussian_filter(
    grace_collection_sh: GRACECollectionSH, r: float = 300.0, lmax: int | None = None
) -> GRACECollectionSH: ...
@overload
def apply_gaussian_filter(
    grace_collection_sh: list[GRACECollectionSH],
    r: float = 300.0,
    lmax: int | None = None,
) -> list[GRACECollectionSH]: ...
def apply_gaussian_filter(
    grace_collection_sh: GRACECollectionSH | list[GRACECollectionSH],
    r: float = 300.0,
    lmax: int | None = None,
) -> GRACECollectionSH | list[GRACECollectionSH]:
    """Apply an isotropic Gaussian filter to a spherical-harmonic collection.

    Each coefficient is multiplied by the degree-dependent Gaussian weight
    (see :func:`gaussian_filter`); ``sigma_C`` and ``sigma_S`` are multiplied by
    the absolute weight. A processing step is appended and the collection is
    updated in place on the returned copy.

    Parameters
    ----------
    grace_collection_sh : GRACECollectionSH or list of GRACECollectionSH
        Collection(s) to filter. A list is processed element-wise.
    r : float, optional
        Gaussian smoothing radius, in kilometres. Default is ``300.0``.
    lmax : int or None, optional
        If given, coefficients of degree greater than ``lmax`` are dropped and
        the filter is built up to ``lmax``. Must be strictly positive. When
        ``None`` (default), all degrees present are kept.

    Returns
    -------
    GRACECollectionSH or list of GRACECollectionSH
        The filtered collection(s) (same container type as the input).
    """
    if isinstance(grace_collection_sh, list):
        return [
            apply_gaussian_filter(grace_collection, r=r, lmax=lmax)
            for grace_collection in grace_collection_sh
        ]

    grace_collection_sh_filtered = grace_collection_sh.copy()
    grace_collection_sh_filtered.data = _core_apply_gaussian_filter(
        grace_collection_sh_filtered.data, r=r, lmax=lmax
    )
    grace_collection_sh_filtered.processing += [f"Gaussian filter (r={r})"]
    grace_collection_sh_filtered.update()
    return grace_collection_sh_filtered


def _core_apply_gaussian_filter(
    grace_sh: pda.DataFrame, r: float, lmax: int | None = None
) -> pda.DataFrame:
    """Apply the Gaussian filter to a table of coefficients.

    Core of :func:`apply_gaussian_filter`, also used directly by gracemb to
    filter unity synthetic signals. Each coefficient is multiplied by the
    weight of its degree (:func:`gaussian_filter`), and each uncertainty by the absolute
    value of that weight.

    Parameters
    ----------
    grace_sh : pandas.DataFrame
        Coefficients with a ``degree`` index level and any of the ``C``,
        ``S``, ``sigma_C`` and ``sigma_S`` columns. It may hold several
        dates.
    r : float
        Gaussian smoothing radius in km.
    lmax : int or None, optional
        If set, the degrees above ``lmax`` are dropped.

    Returns
    -------
    pandas.DataFrame
        The filtered coefficients, with the same index and columns; empty if
        no degree is kept.

    Raises
    ------
    ValueError
        If ``lmax`` is not strictly positive.
    """
    degree_values = grace_sh.index.get_level_values("degree").astype(int).to_numpy()
    if lmax is not None:
        if lmax <= 0:
            raise ValueError("lmax must be strictly positive")
        mask = degree_values <= lmax
    else:
        mask = np.ones_like(degree_values, dtype=bool)

    if not np.any(mask):
        return grace_sh.iloc[0:0].copy()

    degree_values_kept = degree_values[mask]
    if lmax is None:
        lmax_inner = int(degree_values_kept.max())
    else:
        lmax_inner = int(degree_values_kept.max())

    weights = gaussian_filter(r, lmax_inner)
    weights = weights[degree_values_kept]

    result = grace_sh.iloc[mask].copy()
    if "C" in result.columns:
        result["C"] = result["C"].to_numpy() * weights
    if "S" in result.columns:
        result["S"] = result["S"].to_numpy() * weights
    if "sigma_C" in result.columns:
        result["sigma_C"] = result["sigma_C"].to_numpy() * np.abs(weights)
    if "sigma_S" in result.columns:
        result["sigma_S"] = result["sigma_S"].to_numpy() * np.abs(weights)

    return result
