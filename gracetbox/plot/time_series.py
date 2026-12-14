"""Time-series plots of spherical-harmonic coefficients and grid points."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np

from ..utils import ts_fill_with_nan

if TYPE_CHECKING:
    from .. import GRACECollectionGrid, GRACECollectionSH


def plot_sh_time_series(
    *grace_collection_sh_list: GRACECollectionSH,
    coef: str,
    degree: int,
    order: int,
    show: bool = False,
    filename: str | None = None,
    ax: plt.Axes | None = None,
) -> None:
    """Plot the time series of one spherical-harmonic coefficient.

    One line is drawn per collection, with gaps filled by NaN so that missing
    months appear as breaks.

    Parameters
    ----------
    *grace_collection_sh_list : GRACECollectionSH
        Collections to plot. A single list argument is unpacked.
    coef : str
        Coefficient to plot (``"C"`` or ``"S"``).
    degree : int
        Spherical-harmonic degree of the coefficient.
    order : int
        Spherical-harmonic order of the coefficient.
    show : bool, optional
        If ``True``, display the figure. Default is ``False``.
    filename : str or None, optional
        If given, save the figure to this path. Default is ``None``.
    ax : matplotlib.axes.Axes or None, optional
        Axes to draw on. A new figure and axes are created when ``None``.

    Returns
    -------
    None
    """
    if len(grace_collection_sh_list) == 1 and isinstance(
        grace_collection_sh_list[0], list
    ):
        return plot_sh_time_series(
            *grace_collection_sh_list[0],
            coef=coef,
            degree=degree,
            order=order,
            show=show,
            filename=filename,
            ax=ax,
        )

    else:
        if ax is None:
            _, ax = plt.subplots()
        dates = []
        for grace_collection_sh in grace_collection_sh_list:
            dates_t = (
                grace_collection_sh.data.index.get_level_values("date")
                .unique()
                .to_list()
            )
            values_t = grace_collection_sh.data.loc[:, degree, order].values

            dates += list(dates_t)

            new_dates, new_values = ts_fill_with_nan(dates_t, values_t)
            ax.plot(new_dates, new_values, label=grace_collection_sh.name)

        dates = list(sorted(list(set(dates))))
        ax.set_xlim(dates[0], dates[-1])
        ax.set_ylabel(grace_collection_sh_list[0].unit)
        ax.set_xlabel("Date")
        ax.set_title(f"Time series {degree} {order}")
        ax.legend()
        if show:
            plt.show()
        if filename is not None:
            plt.savefig(filename, dpi=600, bbox_inches="tight")


def plot_grid_time_series(
    *grace_collection_grid_list: GRACECollectionGrid,
    lon: int,
    lat: int,
    show: bool = False,
    filename: str | None = None,
    ax: plt.Axes | None = None,
) -> None:
    """Plot the time series of a gridded collection at one location.

    One line is drawn per collection for the grid cell nearest to
    ``(lon, lat)``, with a shaded band spanning plus/minus one ``sigma_ewh``.
    Gaps are filled by NaN so that missing months appear as breaks.

    Parameters
    ----------
    *grace_collection_grid_list : GRACECollectionGrid
        Collections to plot. A single list argument is unpacked.
    lon : int
        Longitude of the point to extract, in degrees.
    lat : int
        Latitude of the point to extract, in degrees.
    show : bool, optional
        If ``True``, display the figure. Default is ``False``.
    filename : str or None, optional
        If given, save the figure to this path. Default is ``None``.
    ax : matplotlib.axes.Axes or None, optional
        Axes to draw on. A new figure and axes are created when ``None``.

    Returns
    -------
    None
    """
    if len(grace_collection_grid_list) == 1 and isinstance(
        grace_collection_grid_list[0], list
    ):
        return plot_grid_time_series(
            *grace_collection_grid_list[0],
            lon=lon,
            lat=lat,
            show=show,
            filename=filename,
            ax=ax,
        )

    else:
        if ax is None:
            _, ax = plt.subplots()
        dates = []
        for grace_collection_grid in grace_collection_grid_list:
            dates_t = grace_collection_grid.data.date.values
            values_t = grace_collection_grid.data.sel(
                lon=lon, lat=lat, method="nearest"
            ).ewh.values
            values_sigma_t = grace_collection_grid.data.sel(
                lon=lon, lat=lat, method="nearest"
            ).sigma_ewh.values

            dates += list(dates_t)

            new_dates, new_values = ts_fill_with_nan(dates_t, values_t)
            _, new_sigma_values = ts_fill_with_nan(dates_t, values_sigma_t)

            new_values = np.array(new_values)
            new_sigma_values = np.array(new_sigma_values)

            ax.plot(new_dates, new_values, label=grace_collection_grid.name)
            ax.fill_between(
                new_dates,
                new_values - new_sigma_values,
                new_values + new_sigma_values,
                alpha=0.4,
                edgecolor=None,
            )

        dates = list(sorted(list(set(dates))))
        ax.set_xlim(dates[0], dates[-1])
        ax.set_ylabel(grace_collection_grid.unit)
        ax.set_xlabel("Date")
        ax.set_title(f"Time series {lon}°E {lat}°N")
        ax.legend()
        if show:
            plt.show()
        if filename is not None:
            plt.savefig(filename, dpi=600, bbox_inches="tight")
