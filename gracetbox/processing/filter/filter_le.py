r"""Lobe-Edge (LE) filter, complementary to the DDK decorrelation filter.

The LE filter of Gauer et al. (2023) further reduces the North-South stripes
that remain after DDK7 filtering. It was designed from the residuals between the GRACE /
GRACE-FO M-SSA solution and a parametric fit (degree-3 polynomial and
monthly climatology): above degree and order 25, sectoral and near-sectoral
coefficients form lobes of amplified residual amplitude. Each LE coefficient
:math:`F^{LE}_{l,m} \geq 1` is the ratio of the local residual amplitude to the
mean residual amplitude of orders -20 to 20 of the same degree, raised to an
exponent :math:`\alpha` (1.5 in Gauer et al., 2023); it is 1 outside the
lobes.
Filtering divides each coefficient by its LE coefficient,
:math:`Y^{LE}_{l,m} = Y_{l,m} / F^{LE}_{l,m}`.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, overload

import pandas as pda

if TYPE_CHECKING:
    from ... import GRACECollectionSH

here_dir = os.path.dirname(os.path.abspath(__file__))
LE_filter_dir = os.path.join(here_dir, "kernels", "LE")


def read_le_filter(le_ddk_filter_level: int) -> pda.DataFrame:
    """Load the Lobe-Edge (LE) filter coefficients built for a DDK level.

    Parameters
    ----------
    le_ddk_filter_level : int
        Level of the DDK filter the LE filter complements, matching a
        ``coefficients_LE_FILTER_DDK<level>.csv`` kernel file (only DDK7 is
        shipped).

    Returns
    -------
    pandas.DataFrame
        The filter coefficients read from the CSV kernel file, indexed by its
        first three columns.

    Raises
    ------
    ValueError
        If no kernel file is available for the requested level.
    """
    le_ddk_filter_level_available = os.listdir(LE_filter_dir)
    filename = f"coefficients_LE_FILTER_DDK{le_ddk_filter_level:1d}.csv"

    if filename in le_ddk_filter_level_available:
        return pda.read_csv(os.path.join(LE_filter_dir, filename), index_col=[0, 1, 2])
    else:
        raise ValueError(
            f"Asked LE filter is not available. Current available LE filters are: {le_ddk_filter_level_available}"
        )


@overload
def apply_le_filter(
    grace_collection_sh: GRACECollectionSH, le_ddk_filter_level: int
) -> GRACECollectionSH: ...
@overload
def apply_le_filter(
    grace_collection_sh: list[GRACECollectionSH], le_ddk_filter_level: int
) -> list[GRACECollectionSH]: ...
def apply_le_filter(
    grace_collection_sh: GRACECollectionSH | list[GRACECollectionSH],
    le_ddk_filter_level: int = 7,
) -> GRACECollectionSH | list[GRACECollectionSH]:
    """Apply the Lobe-Edge (LE) filter to SH solutions.

    To be applied after the DDK filter of the same level (DDK7 + LE in
    Gauer et al., 2023). Each coefficient is divided by the LE coefficient of its degree and
    order, over the degree range present in the data, and a processing step is
    appended.

    Parameters
    ----------
    grace_collection_sh : GRACECollectionSH or list of GRACECollectionSH
        DDK-filtered SH collection(s). A list is processed element-wise.
    le_ddk_filter_level : int, optional
        Level of the DDK filter already applied. Default is ``7``.

    Returns
    -------
    GRACECollectionSH or list of GRACECollectionSH
        The filtered collection(s) (same container type as the input).
    """
    if isinstance(grace_collection_sh, list):
        return [
            apply_le_filter(grace_collection, le_ddk_filter_level=le_ddk_filter_level)
            for grace_collection in grace_collection_sh
        ]

    else:
        grace_collection_sh_filtered = grace_collection_sh.copy()

        grace_collection_sh_filtered.data = _core_apply_le_filter(
            grace_collection_sh_filtered.data, le_ddk_filter_level
        )

        grace_collection_sh_filtered.processing += [
            f"LE (DDK{le_ddk_filter_level:1d}) filtered"
        ]
        grace_collection_sh_filtered.update()

        return grace_collection_sh_filtered


def _core_apply_le_filter(
    grace_sh: pda.DataFrame, le_ddk_filter_level: int
) -> pda.DataFrame:
    """Apply the Lobe-Edge (LE) filter to a table of coefficients.

    Core of :func:`apply_le_filter`, also used directly by gracemb to filter
    unity synthetic signals like the GRACE / GRACE-FO solutions. The
    coefficients are divided, degree and order-wise, by the ``GRACE``
    coefficients of the LE kernel (:func:`read_le_filter`) over the degree range
    of the data; ``sigma_C`` and ``sigma_S`` are divided by the same ``C`` and
    ``S`` coefficients.

    Parameters
    ----------
    grace_sh : pandas.DataFrame
        Coefficients indexed by ``("degree", "order")`` (or with a leading
        ``date`` level), with columns ``C``, ``S``, ``sigma_C`` and
        ``sigma_S``.
    le_ddk_filter_level : int
        Level of the DDK filter the LE kernel was built for (only 7 is
        shipped).

    Returns
    -------
    pandas.DataFrame
        The filtered coefficients.

    Raises
    ------
    ValueError
        If no LE kernel is available for the requested level.
    """
    deg_min = grace_sh.index.get_level_values("degree").min()
    deg_max = grace_sh.index.get_level_values("degree").max()

    coefficient = (
        read_le_filter(le_ddk_filter_level).loc["GRACE"].loc[deg_min:deg_max, :]
    )
    coefficient["sigma_C"] = coefficient["C"]
    coefficient["sigma_S"] = coefficient["S"]
    return grace_sh / coefficient
