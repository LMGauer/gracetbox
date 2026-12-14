"""DDK decorrelation filter (Kusche, 2007; Kusche et al., 2009)."""

from __future__ import annotations

import os
import pickle
from typing import TYPE_CHECKING, overload

import numpy as np
import pandas as pda
from tqdm.auto import tqdm

from ...utils import (
    UncertaintyMethod,
    available_cpus,
    multiprocessing_context,
    propagate_uncertainty_mc,
    resolve_uncertainty_method,
    worker_multi_args,
)

if TYPE_CHECKING:
    from ... import GRACECollectionSH

here_dir = os.path.dirname(os.path.abspath(__file__))
apply_ddk_filter_dir = os.path.join(here_dir, "kernels", "DDK")


def read_ddk_filter(ddk_filter_level: int) -> np.ndarray:
    """Load the pickled DDK filter matrices for a given filter level.

    Parameters
    ----------
    ddk_filter_level : int
        DDK filter level, between 1 and 8 inclusive.

    Returns
    -------
    numpy.ndarray
        The block-structured DDK filter weight matrices read from the
        ``DDK<level>.ddk`` kernel file.

    Raises
    ------
    ValueError
        If ``ddk_filter_level`` is outside the range 1-8.
    """
    if ddk_filter_level >= 1 and ddk_filter_level <= 8:
        filename = os.path.join(apply_ddk_filter_dir, f"DDK{ddk_filter_level:1d}.ddk")
        with open(filename, "rb") as file:
            return pickle.load(file)
    else:
        raise ValueError("The DDK filter level must be between 1 and 8")


@overload
def apply_ddk_filter(
    grace_collection_sh: GRACECollectionSH,
    ddk_filter_level: int,
    n_mc: int | None = None,
    uncertainty_method: UncertaintyMethod = "mc",
) -> GRACECollectionSH: ...
@overload
def apply_ddk_filter(
    grace_collection_sh: list[GRACECollectionSH],
    ddk_filter_level: int,
    n_mc: int | None = None,
    uncertainty_method: UncertaintyMethod = "mc",
) -> list[GRACECollectionSH]: ...
def apply_ddk_filter(
    grace_collection_sh: GRACECollectionSH | list[GRACECollectionSH],
    ddk_filter_level: int,
    n_mc: int | None = None,
    uncertainty_method: UncertaintyMethod = "mc",
) -> GRACECollectionSH | list[GRACECollectionSH]:
    """Apply a DDK decorrelation filter to SH solutions.

    The non-isotropic DDK filter reduces the North-South stripes of the GRACE /
    GRACE-FO solutions. Its eight levels range from the strongest smoothing
    (DDK1) to the weakest (DDK8); Gauer et al. (2023) use DDK7, followed
    by the Lobe-Edge filter (:func:`~gracetbox.processing.filter.filter_le.apply_le_filter`).
    Dates are filtered in parallel and a processing step is appended.

    Parameters
    ----------
    grace_collection_sh : GRACECollectionSH or list of GRACECollectionSH
        SH collection(s) to filter. A list is processed element-wise.
    ddk_filter_level : int
        DDK filter level, between 1 and 8.
    n_mc : int or None, optional
        Number of Monte Carlo realisations. When None, the Monte Carlo
        propagation converges adaptively, up to 500 realisations.
    uncertainty_method : {"mc", "approx", "none"}, default "mc"
        Propagation of ``sigma_C`` / ``sigma_S``: Monte Carlo, first-order
        approximation (the absolute filter weights applied to sigma) or none
        (sigma set to zero).

    Returns
    -------
    GRACECollectionSH or list of GRACECollectionSH
        The filtered collection(s), truncated to degrees below 121.
    """
    uncertainty_method, n_mc = resolve_uncertainty_method(uncertainty_method, n_mc)

    if isinstance(grace_collection_sh, list):
        return [
            apply_ddk_filter(
                grace_collection,
                ddk_filter_level=ddk_filter_level,
                n_mc=n_mc,
                uncertainty_method=uncertainty_method,
            )
            for grace_collection in grace_collection_sh
        ]

    else:
        grace_collection_sh_filtered = grace_collection_sh.copy()
        dates = grace_collection_sh_filtered.data.index.get_level_values(
            "date"
        ).unique()

        queue = []
        for date in dates:
            queue.append(
                (
                    _pool_apply_ddk_filter,
                    [
                        grace_collection_sh_filtered.data.loc[date:date, :, :],
                        ddk_filter_level,
                        n_mc,
                        uncertainty_method,
                    ],
                )
            )

        with multiprocessing_context().Pool(available_cpus()) as pool:
            results = list(
                tqdm(
                    pool.imap_unordered(worker_multi_args, queue),
                    total=len(queue),
                    smoothing=0,
                    desc=f"Applying DDK{ddk_filter_level:1d} filter on {', '.join(grace_collection_sh_filtered.releases):}...",
                )
            )

        grace_collection_sh_filtered.data = pda.concat(
            results, names=["date", "degree", "order"]
        ).sort_index()
        grace_collection_sh_filtered.processing += [
            f"DDK{ddk_filter_level:1d} filtered"
        ]
        return grace_collection_sh_filtered


def _pool_apply_ddk_filter(
    grace_monthly_sh: pda.DataFrame,
    ddk_filter_level: int,
    n_mc: int | None = None,
    uncertainty_method: UncertaintyMethod = "mc",
) -> pda.DataFrame:
    """Apply the DDK filter to the coefficients of a single epoch.

    Core of :func:`apply_ddk_filter`, run once per date (in parallel by the
    public function). It is also used directly by gracemb to filter
    unity synthetic signals. The DDK kernel blocks are applied order by
    order, from degree 2 up to the smaller of the data and kernel maximum degrees;
    degrees 0 and 1 are left unchanged.

    Parameters
    ----------
    grace_monthly_sh : pandas.DataFrame
        Coefficients of one epoch, indexed by ``("degree", "order")`` or by
        ``("date", "degree", "order")`` with a single date, with columns
        ``C`` and ``S`` and, optionally, ``sigma_C`` and ``sigma_S``.
    ddk_filter_level : int
        DDK filter level (1 to 8, 1 being the strongest smoothing).
    n_mc : int or None, optional
        Number of Monte Carlo realisations for ``uncertainty_method="mc"``.
    uncertainty_method : {"mc", "approx", "none"}, default "mc"
        Propagation of ``sigma_C`` / ``sigma_S``: ``"mc"`` draws ``n_mc``
        realisations, ``"approx"`` applies the absolute value of the kernel
        to the sigmas (first-order approximation) and ``"none"`` sets them to
        zero. ``"mc"`` with ``n_mc`` None or 0 falls back to ``"approx"``.

    Returns
    -------
    pandas.DataFrame
        Filtered coefficients with columns ``C``, ``S``, ``sigma_C`` and
        ``sigma_S`` (zero when absent from the input), with the input index
        levels, sorted and truncated to degrees below 121.

    Raises
    ------
    AssertionError
        If the input holds several dates.
    """
    W = read_ddk_filter(ddk_filter_level)

    l_vals = grace_monthly_sh.index.get_level_values("degree").values
    m_vals = grace_monthly_sh.index.get_level_values("order").values

    deg_max_data = int(np.max(l_vals))
    deg_max_ddk = W.shape[1] - 1
    deg_max_shar = min(deg_max_data, deg_max_ddk)

    xlm = np.zeros((2, deg_max_data + 1, deg_max_data + 1))
    sigma_xlm = np.zeros((2, deg_max_data + 1, deg_max_data + 1))

    # Vectorization: use NumPy indexing instead of a Python loop
    xlm[0, l_vals, m_vals] = grace_monthly_sh.C.values
    xlm[1, l_vals, m_vals] = grace_monthly_sh.S.values

    if "sigma_C" in grace_monthly_sh.columns.to_list():
        sigma_xlm[0, l_vals, m_vals] = grace_monthly_sh.sigma_C.values
        sigma_xlm[1, l_vals, m_vals] = grace_monthly_sh.sigma_S.values

    # Local helper to apply W (same logic as before)
    def _apply_W_to_xlm(xlm_in):
        x = xlm_in.copy()
        x[0, 2 : deg_max_shar + 1, 0] = np.dot(
            W[0, 0].T[: deg_max_shar - 1, : deg_max_shar - 1],
            x[0, 2 : deg_max_shar + 1, 0],
        )
        x[0, 2 : deg_max_shar + 1, 1] = np.dot(
            W[0, 1].T[: deg_max_shar - 1, : deg_max_shar - 1],
            x[0, 2 : deg_max_shar + 1, 1],
        )
        x[1, 2 : deg_max_shar + 1, 1] = np.dot(
            W[1, 1].T[: deg_max_shar - 1, : deg_max_shar - 1],
            x[1, 2 : deg_max_shar + 1, 1],
        )
        for i in range(2, deg_max_shar + 1):
            x[0, i : deg_max_shar + 1, i] = np.dot(
                W[0, i].T[: deg_max_shar + 1 - i, : deg_max_shar + 1 - i],
                x[0, i : deg_max_shar + 1, i],
            )
            x[1, i : deg_max_shar + 1, i] = np.dot(
                W[1, i].T[: deg_max_shar + 1 - i, : deg_max_shar + 1 - i],
                x[1, i : deg_max_shar + 1, i],
            )
        return x

    # Deterministic filtering (mean)
    xlm_filtered = _apply_W_to_xlm(xlm)

    # Uncertainty propagation
    if uncertainty_method == "mc" and n_mc and n_mc > 0:
        sigma_xlm = propagate_uncertainty_mc(xlm, sigma_xlm, n_mc, _apply_W_to_xlm)
    elif uncertainty_method == "none":
        sigma_xlm = np.zeros_like(sigma_xlm)
    else:
        # method == 'approx': apply absolute matrix to sigma (first-order linear approximation)
        sigma_xlm[0, 2 : deg_max_shar + 1, 0] = np.dot(
            abs(W[0, 0].T[: deg_max_shar - 1, : deg_max_shar - 1]),
            sigma_xlm[0, 2 : deg_max_shar + 1, 0],
        )
        sigma_xlm[0, 2 : deg_max_shar + 1, 1] = np.dot(
            abs(W[0, 1].T[: deg_max_shar - 1, : deg_max_shar - 1]),
            sigma_xlm[0, 2 : deg_max_shar + 1, 1],
        )
        sigma_xlm[1, 2 : deg_max_shar + 1, 1] = np.dot(
            abs(W[1, 1].T[: deg_max_shar - 1, : deg_max_shar - 1]),
            sigma_xlm[1, 2 : deg_max_shar + 1, 1],
        )
        for i in range(2, deg_max_shar + 1):
            sigma_xlm[0, i : deg_max_shar + 1, i] = np.dot(
                abs(W[0, i].T[: deg_max_shar + 1 - i, : deg_max_shar + 1 - i]),
                sigma_xlm[0, i : deg_max_shar + 1, i],
            )
            sigma_xlm[1, i : deg_max_shar + 1, i] = np.dot(
                abs(W[1, i].T[: deg_max_shar + 1 - i, : deg_max_shar + 1 - i]),
                sigma_xlm[1, i : deg_max_shar + 1, i],
            )

    if "date" in grace_monthly_sh.index.names:
        date = grace_monthly_sh.index.get_level_values("date").unique().to_list()
        assert len(date) == 1, "The input DataFrame must contain only one date"
        date = date[0]

        # Vectorization: create DataFrame directly without a loop
        df = pda.DataFrame(
            {
                "date": np.full_like(l_vals, date, dtype=object),
                "degree": l_vals.astype(int),
                "order": m_vals.astype(int),
                "C": xlm_filtered[0, l_vals, m_vals].astype(float),
                "S": xlm_filtered[1, l_vals, m_vals].astype(float),
                "sigma_C": sigma_xlm[0, l_vals, m_vals].astype(float),
                "sigma_S": sigma_xlm[1, l_vals, m_vals].astype(float),
            }
        )
        return (
            df.set_index(["date", "degree", "order"]).sort_index().query("degree < 121")
        )

    else:
        # Vectorization: create DataFrame directly without a loop
        df = pda.DataFrame(
            {
                "degree": l_vals.astype(int),
                "order": m_vals.astype(int),
                "C": xlm_filtered[0, l_vals, m_vals].astype(float),
                "S": xlm_filtered[1, l_vals, m_vals].astype(float),
                "sigma_C": sigma_xlm[0, l_vals, m_vals].astype(float),
                "sigma_S": sigma_xlm[1, l_vals, m_vals].astype(float),
            }
        )
        return df.set_index(["degree", "order"]).sort_index().query("degree < 121")
