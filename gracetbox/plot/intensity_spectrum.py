"""Degree-amplitude (intensity) spectrum of spherical-harmonic solutions."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pda

from ..utils import large_cmap

if TYPE_CHECKING:
    from .. import GRACECollectionSH


def plot_intensity_spectrum(
    grace_collection: GRACECollectionSH | pda.DataFrame,
    show: bool = False,
    filename: str = "",
    cmap: mpl.colormaps | str = large_cmap,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Plot the spherical-harmonic coefficients as a degree/order triangle.

    The absolute value of every ``C`` (order >= 0) and ``S`` (mapped to
    negative order) coefficient is drawn on a logarithmic colour scale, with a
    secondary axis giving the approximate spatial wavelength for each degree.

    Parameters
    ----------
    grace_collection : GRACECollectionSH or pandas.DataFrame
        Collection or coefficient table. A ``DataFrame`` must be indexed by
        ``degree`` and ``order`` with columns ``C`` and ``S``.
    show : bool, optional
        If ``True``, display the figure. Default is ``False``.
    filename : str, optional
        If non-empty, save the figure to this path. Default is ``""``.
    cmap : matplotlib.colors.Colormap or str, optional
        Colormap used for the plot. Defaults to the package's ``large_cmap``.
    vmin, vmax : float or None, optional
        Lower and upper bounds of the logarithmic colour scale. When ``None``,
        each bound is set from the mean plus/minus two standard deviations of
        the ``log10`` of the non-zero absolute coefficients. ``vmin`` must be
        strictly positive.

    Returns
    -------
    None
    """
    if isinstance(grace_collection, pda.DataFrame):
        grace_collection_data = deepcopy(grace_collection)
    else:
        grace_collection_data = deepcopy(grace_collection.data)

    cols_name = list(grace_collection_data.index.names)
    deg_min = grace_collection_data.index.get_level_values("degree").min()
    deg_max = grace_collection_data.index.get_level_values("degree").max()

    sh_coeff_c = grace_collection_data["C"].rename("X")
    sh_coeff_s = grace_collection_data["S"].rename("X")

    sh_coeff_s = sh_coeff_s.reset_index().query("order > 0")
    sh_coeff_s["order"] = -sh_coeff_s["order"]
    sh_coeff_s = sh_coeff_s.set_index(cols_name).sort_index()

    sh_coeff_x = pda.concat([sh_coeff_c, sh_coeff_s], ignore_index=False).sort_index()
    sh_coeff_x_abs = abs(sh_coeff_x.X.values)

    if vmin is None or vmax is None:
        idx_no0 = sh_coeff_x_abs > 0
        val_no0_log = np.log10(sh_coeff_x_abs[idx_no0])
        mu = np.mean(val_no0_log)
        sigma = np.std(val_no0_log - mu)

        if vmin is None:
            vmin = 10 ** (mu - 2 * sigma)
        if vmax is None:
            vmax = 10 ** (mu + 2 * sigma)

    assert vmin > 0, "vmin must be greater than 0, as the colormap is in log scale"
    is_max = sh_coeff_x_abs.max() > vmax
    is_min = sh_coeff_x_abs.min() < vmin
    sh_coeff_x[(sh_coeff_x == 0)] = vmin

    cNorm = mpl.colors.LogNorm(vmin=vmin, vmax=vmax)
    scalarMap = mpl.cm.ScalarMappable(norm=cNorm, cmap=cmap)

    _, ax = plt.subplots(1, 1, figsize=(5.5, 7))
    grace_data = sh_coeff_x.to_xarray().X.sortby("degree", ascending=False)
    ax.imshow(
        abs(grace_data), cmap=cmap, norm=cNorm, interpolation="nearest", aspect="auto"
    )
    ax.set_xlabel("Order")
    ax.set_ylabel("Degree")

    minor_ticks, minor_labels, major_ticks, major_labels = [], [], [], []
    for i, o in enumerate(range(-deg_max, deg_max + 1)):
        if (o % 30 == 0 and deg_max - abs(o) > 19) or o == deg_max or o == -deg_max:
            major_ticks.append(i)
            major_labels.append(o)
        elif o % 2 == 0:
            minor_ticks.append(i)
            minor_labels.append("")
    ax.set_xticks(major_ticks)
    ax.set_xticklabels(major_labels)
    ax.set_xticks(minor_ticks, minor=True)
    ax.set_xticklabels(minor_labels, minor=True)
    minor_ticks, minor_labels, major_ticks, major_labels = [], [], [], []
    for i, d in enumerate(range(deg_max, deg_min - 1, -1)):
        if d in (deg_max, deg_min) or d % 20 == 0 and deg_max - d > 9:
            major_ticks.append(i)
            major_labels.append(d)
        elif d % 2 == 0:
            minor_ticks.append(i)
            minor_labels.append("")
    ax.set_yticks(major_ticks)
    ax.set_yticklabels(major_labels)
    ax.set_yticks(minor_ticks, minor=True)
    ax.set_yticklabels(minor_labels, minor=True)

    ax_twin = ax.twinx()
    ylim = ax.get_ylim()
    P_Earth = 2 * np.pi * 6371
    ax_twin.set_ylim((ylim[1], ylim[0]))
    major_ticks = [max(int(deg_min), 1), 20, 40, 80, int(deg_max)]
    major_labels = [int(P_Earth / d) for d in major_ticks]
    major_ticks = [d - deg_min for d in major_ticks]
    ax_twin.set_yticks(major_ticks)
    ax_twin.set_yticklabels(major_labels)
    ax_twin.set_ylabel("Wavelenght [km]")

    if is_max or is_min:
        if is_max and is_min:
            cb = plt.colorbar(
                scalarMap, orientation="horizontal", fraction=0.1, extend="both", ax=ax
            )
        elif is_min:
            cb = plt.colorbar(
                scalarMap, orientation="horizontal", fraction=0.1, extend="min", ax=ax
            )
        else:
            cb = plt.colorbar(
                scalarMap, orientation="horizontal", fraction=0.1, extend="max", ax=ax
            )
    else:
        cb = plt.colorbar(scalarMap, orientation="horizontal", fraction=0.1, ax=ax)

    if not isinstance(grace_collection, pda.DataFrame):
        cb.set_label(grace_collection.unit)

    if filename:
        plt.savefig(filename, dpi=600, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()
