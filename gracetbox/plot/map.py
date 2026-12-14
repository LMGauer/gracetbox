"""Map plotting of gridded fields with Cartopy or PyGMT."""

from __future__ import annotations

import calendar
import contextlib
import datetime
from math import ceil, floor
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from ..grid.format import grid360to180
from ..utils import cmap2cpt_linear, large_cmap

if TYPE_CHECKING:
    from .. import GRACECollectionGrid


def plot_map(
    grace_collection: GRACECollectionGrid,
    mtype: str = "",
    show: bool = False,
    filename: str = "",
    region: list[float] | None = None,
    cmap: mpl.colormaps | str = large_cmap,
    vmin: float | None = None,
    vmax: float | None = None,
    add: list | None = None,
    engine: str = "cartopy",
) -> None:
    """Plot a map of a gridded collection or of one of its fitted model fields.

    Depending on ``mtype`` the mapped field is a fitted ``trend``,
    ``annual_amplitude`` or ``half_annual_amplitude`` (computed via
    :meth:`GRACECollectionGrid.model`), or the grid for a single date given as
    ``"YYYY-MM-DD"``. Nothing is drawn if ``mtype`` is not recognised.

    Parameters
    ----------
    grace_collection : GRACECollectionGrid
        Gridded collection to map.
    mtype : str, optional
        Field to map: ``"trend"``, ``"annual_amplitude"``,
        ``"half_annual_amplitude"`` or a ``"YYYY-MM-DD"`` date string. Default
        is ``""``.
    show : bool, optional
        If ``True``, display the figure. Default is ``False``.
    filename : str, optional
        If non-empty, save the figure to this path. Default is ``""``.
    region : list of float or None, optional
        Bounding box ``[lon_min, lon_max, lat_min, lat_max]`` in degrees.
        Defaults to the whole globe ``[-180, 180, -90, 90]``.
    cmap : matplotlib.colors.Colormap or str, optional
        Colormap used for the plot. Defaults to the package's ``large_cmap``.
    vmin, vmax : float or None, optional
        Colour-scale bounds. When ``None`` they are set to defaults that depend
        on ``mtype``.
    add : list or None, optional
        Optional geometry (with a ``to_crs``/``plot`` interface) drawn as an
        overlay. Default is ``None``.
    engine : str, optional
        Plotting backend: ``"cartopy"`` (default) or ``"pygmt"``.

    Returns
    -------
    None
    """
    if region is None:
        region = [-180, 180, -90, 90]
    grid = xr.DataArray()
    unit = ""
    if mtype.lower() == "trend":
        grid = grace_collection.model()["trend"]
        if vmin is None or vmax is None:
            vmin = -5
            vmax = 5
        unit = "Equivalent Water Height variations [cm/yr]"

    elif mtype.lower() == "annual_amplitude":
        grid = grace_collection.model()["annual_amplitude"]
        if vmin is None or vmax is None:
            vmin = -20
            vmax = 20
        unit = "Equivalent Water Height [cm]"

    elif mtype.lower() == "half_annual_amplitude":
        grid = grace_collection.model()["half_annual_amplitude"]
        if vmin is None or vmax is None:
            vmin = -20
            vmax = 20
        unit = "Equivalent Water Height [cm]"

    else:
        date = None
        with contextlib.suppress(ValueError):
            date = datetime.datetime.strptime(mtype, "%Y-%m-%d").date()
        if date is not None:
            grid = grace_collection[date].data
            if vmin is None or vmax is None:
                vmin = -30
                vmax = 30
            unit = "Equivalent Water Height [cm]"

    if vmin is not None and vmax is not None:
        _plot_map = _plot_map_pygmt if engine == "pygmt" else _plot_map_cartopy

        _plot_map(
            grid=grid,
            show=show,
            filename=filename,
            region=region,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            unit=unit,
            add=add,
        )


def _plot_map_cartopy(
    grid: xr.DataArray,
    show: bool = False,
    filename: str | None = None,
    region: list[float] | None = None,
    cmap: mpl.colormaps | str = large_cmap,
    vmin: float | None = None,
    vmax: float | None = None,
    unit: str = "EWH [cm/yr]",
    add: list | None = None,
) -> None:
    import cartopy
    import cartopy.crs as ccrs

    if region is None:
        region = [-180, 180, -90, 90]
    grid_cp = grid360to180(grid.copy())

    [lon_min, lon_max, lat_min, lat_max] = region

    proj = ccrs.Robinson(
        central_longitude=0, globe=None, false_easting=None, false_northing=None
    )
    if len(region) == 4:
        lon_0 = (lon_min + lon_max) / 2
        lat_0 = (lat_min + lat_max) / 2
        lat_1 = (lat_0 + lat_max) / 2
        lat_2 = (lat_min + lat_0) / 2

        if lat_1 + lat_2 != 0:
            proj = ccrs.AlbersEqualArea(
                central_longitude=lon_0,
                central_latitude=lat_0,
                false_easting=None,
                false_northing=None,
                standard_parallels=(lat_1, lat_2),
                globe=None,
            )

    height, width = 4.5, 8

    fig = plt.figure(figsize=(width, height))
    gs = fig.add_gridspec(2, 1, height_ratios=[20, 1], hspace=0.51, wspace=0)
    ax = fig.add_subplot(gs[0], projection=proj)
    ax_cbar = fig.add_subplot(gs[1])

    vals_ext = grid_cp.sel(
        lon=slice(lon_min, lon_max), lat=slice(lat_max, lat_min)
    ).values
    vals_ext[vals_ext == np.inf] = np.nan
    vals_ext[vals_ext == -np.inf] = np.nan

    if vmin is not None and vmax is not None:
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    else:
        norm = mpl.colors.CenteredNorm()

    ext_min, ext_max = False, False
    if vmin is not None and np.nanmin(vals_ext) < vmin:
        ext_min = True
    if vmax is not None and np.nanmax(vals_ext) > vmax:
        ext_max = True

    if ext_max and ext_min:
        extend = "both"
    elif ext_max:
        extend = "max"
    elif ext_min:
        extend = "min"
    else:
        extend = "neither"

    if grid_cp.lon.max() == 180:
        grid_cp = grid_cp.loc[
            :, : grid_cp.lon.values[-2]
        ]  # Values with lon==180 are flagged bad values and mask all the graphe

    img = ax.pcolormesh(
        grid_cp.lon.values,
        grid_cp.lat.values,
        grid_cp.values,
        cmap=cmap,
        norm=norm,
        transform=ccrs.PlateCarree(),
    )

    if add is not None:
        add.to_crs(proj).plot(
            ax=ax, facecolor=(0, 0, 0, 0), edgecolor="green", linewidth=1
        )

    ax.set_extent(region, crs=ccrs.PlateCarree())
    if "AlbersEqualArea" in str(type(proj)):
        vertices = [
            (lon, lat_min) for lon in range(floor(lon_min), ceil(lon_max), 1)
        ] + [(lon, lat_max) for lon in range(floor(lon_max), ceil(lon_min), -1)]
        boundary = mpl.path.Path(vertices)
        ax.set_boundary(boundary, transform=ccrs.PlateCarree())

    cbar_label = unit
    cbar = plt.colorbar(
        img,
        label=cbar_label,
        orientation="horizontal",
        norm=norm,
        extend=extend,
        cax=ax_cbar,
    )
    if unit == "Month":
        if vmax == 12:
            cbar.set_ticks([x for x in range(vmax)])
            cbar.set_ticklabels(
                [calendar.month_name[x + 1] for x in range(vmax)], rotation=45
            )
        elif vmax == 6:
            cbar.set_ticks([x for x in range(vmax)])
            cbar.set_ticklabels(
                [
                    calendar.month_name[x + 1] + "\n" + calendar.month_name[x + 1 + 6]
                    for x in range(vmax)
                ],
                rotation=45,
            )

    ax.coastlines(resolution="50m", linewidth=0.3)
    ax.add_feature(
        cartopy.feature.NaturalEarthFeature(
            category="physical",
            name="rivers_lake_centerlines",
            scale="50m",
            facecolor="none",
            alpha=0.7,
        ),
        linestyle="-",
        edgecolor="k",
        alpha=0.75,
        linewidth=0.2,
    )
    ax.add_feature(
        cartopy.feature.NaturalEarthFeature(
            category="physical", name="lakes", scale="50m", facecolor="none", alpha=0.7
        ),
        linestyle="-",
        edgecolor="k",
        alpha=0.75,
        linewidth=0.2,
    )

    gl = ax.gridlines(
        draw_labels=True,
        linewidth=0.5,
        color="grey",
        alpha=0.75,
        linestyle=":",
        rotate_labels=False,
    )

    if region == [-180, 180, -90, 90] or region == [0, 360, -90, 90]:
        gl.xlocator = mpl.ticker.FixedLocator([-180, -120, -45, 0, 45, 120, 180])
        gl.ylocator = mpl.ticker.FixedLocator([-90, -60, -30, 0, 30, 60, 90])

    if filename is not None:
        plt.savefig(filename, dpi=600, bbox_inches="tight")

    if show:
        plt.show()
    plt.close()


def _plot_map_pygmt(
    grid: xr.DataArray,
    show: bool = False,
    filename: str | None = None,
    region: list[float] | None = None,
    cmap: mpl.colormaps | str = large_cmap,
    vmin: float | None = None,
    vmax: float | None = None,
    unit: str = "EWH [cm/yr]",
    smooth: bool = False,
    add: list | None = None,
):
    import pygmt

    if region is None:
        region = [-180, 180, -90, 90]
    if isinstance(cmap, mpl.colors.LinearSegmentedColormap):
        cmap = cmap2cpt_linear(cmap, vmin=vmin, vmax=vmax)
    elif isinstance(cmap, str):
        cmap = cmap2cpt_linear(mpl.colormaps.get_cmap(cmap), vmin=vmin, vmax=vmax)

    fig = pygmt.Figure()
    if region == [-180, 180, -90, 90]:
        proj = "N0"
    else:
        proj = f"C{(region[0] + region[1]) / 2:.1f}/{(region[2] + region[3]) / 2:.1f}"
    proj += "/8i"

    fig.basemap(frame="afg", region=region, projection=proj)

    if smooth:
        fig.grdimage(grid, cmap=cmap, verbose="q", dpi=300)
    else:
        fig.grdimage(grid, cmap=cmap, verbose="q", projection=proj)

    if add is not None:
        fig.plot(add, pen="1.5p,red")

    fig.coast(shorelines="1/0.5p")
    fig.coast(shorelines="2/0.35p")
    fig.coast(shorelines="3/0.2p")

    fig.colorbar(DJ="CB+h", frame=f"xaf+l{unit}", cmap=cmap)

    if filename is not None:
        fig.savefig(filename)
    if show:
        fig.show()
