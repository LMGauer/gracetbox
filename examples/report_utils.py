import calendar
import datetime
import os
import random
import shutil

import cartopy
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pda
import xarray as xr
from cartopy import crs as ccrs
from matplotlib.dates import relativedelta
from PIL import Image

from gracetbox import GRACECollectionGrid
from gracetbox.analysis.modeling import model_poly3_n_2sins
from gracetbox.config import _ocean_grid_file


def comparing_sol_n_step(data, method, subplot_adj=None, method_kwargs=None):
    """Render a 3x3 comparison figure for two solutions, each with two steps.

    Every solution/step field, the step-to-step differences, the
    solution-to-solution differences and the total cross-difference are plotted
    to temporary PNG files via ``method``, then assembled as thumbnails in a
    single 3x3 Matplotlib figure that is shown on screen. The temporary
    directory is removed afterwards.

    Parameters
    ----------
    data : dict
        Nested mapping ``{solution_name: {step_name: collection}}`` with exactly
        two solutions, each holding the same two steps. The collections must
        support subtraction and be accepted by ``method``.
    method : callable
        Plotting function called as
        ``method(collection, filename=<png path>, **method_kwargs)``.
    subplot_adj : dict, optional
        Keyword arguments forwarded to
        :func:`matplotlib.pyplot.subplots_adjust`. Defaults to ``{}``.
    method_kwargs : dict, optional
        Extra keyword arguments forwarded to ``method``. Defaults to ``{}``.

    Returns
    -------
    None
    """
    if method_kwargs is None:
        method_kwargs = {}
    if subplot_adj is None:
        subplot_adj = {}
    assert len(list(data.keys())) == 2, (
        "Expecting a dict with two GRACE solutions and for each solutions two steps"
    )
    sol_1_name = list(data.keys())[0]
    sol_2_name = list(data.keys())[1]

    step_1_name = list(data[sol_1_name].keys())[0]
    assert list(data[sol_2_name].keys())[0] == step_1_name, (
        "Expecting same step for each solution"
    )
    step_2_name = list(data[sol_1_name].keys())[1]
    assert list(data[sol_2_name].keys())[1] == step_2_name, (
        "Expecting same step for each solution"
    )

    sol_1_step_1 = data[sol_1_name][step_1_name]
    sol_1_step_2 = data[sol_1_name][step_2_name]
    sol_2_step_1 = data[sol_2_name][step_1_name]
    sol_2_step_2 = data[sol_2_name][step_2_name]

    temp_dir = f"Temp_plot_{random.randint(0, 10000):05d}"
    os.makedirs(temp_dir, exist_ok=True)

    method(
        sol_1_step_1,
        filename=os.path.join(temp_dir, "sol_1_step_1.png"),
        **method_kwargs,
    )
    method(
        sol_1_step_2,
        filename=os.path.join(temp_dir, "sol_1_step_2.png"),
        **method_kwargs,
    )
    method(
        sol_2_step_1,
        filename=os.path.join(temp_dir, "sol_2_step_1.png"),
        **method_kwargs,
    )
    method(
        sol_2_step_2,
        filename=os.path.join(temp_dir, "sol_2_step_2.png"),
        **method_kwargs,
    )

    sol_1_diff_step = sol_1_step_2 - sol_1_step_1
    sol_2_diff_step = sol_2_step_2 - sol_2_step_1
    method(
        sol_1_diff_step,
        filename=os.path.join(temp_dir, "sol_1_diff_step.png"),
        **method_kwargs,
    )
    method(
        sol_2_diff_step,
        filename=os.path.join(temp_dir, "sol_2_diff_step.png"),
        **method_kwargs,
    )

    diff_sol_step_1 = sol_1_step_1 - sol_2_step_1
    diff_sol_step_2 = sol_1_step_2 - sol_2_step_2
    method(
        diff_sol_step_1,
        filename=os.path.join(temp_dir, "diff_sol_step_1.png"),
        **method_kwargs,
    )
    method(
        diff_sol_step_2,
        filename=os.path.join(temp_dir, "diff_sol_step_2.png"),
        **method_kwargs,
    )

    diff_total_from_steps = sol_1_diff_step - sol_2_diff_step
    diff_total_from_sols = diff_sol_step_2 - diff_sol_step_1
    method(
        diff_total_from_steps,
        filename=os.path.join(temp_dir, "diff_total_from_steps.png"),
        **method_kwargs,
    )
    method(
        diff_total_from_sols,
        filename=os.path.join(temp_dir, "diff_total_from_sols.png"),
        **method_kwargs,
    )

    fig, axs = plt.subplots(3, 3, figsize=(15, 15))

    axs[0, 0].text(
        0.5,
        1.1,
        step_1_name,
        transform=axs[0, 0].transAxes,
        ha="center",
        va="bottom",
        weight="bold",
        fontsize=10,
    )
    axs[0, 0].text(
        -0.1,
        0.5,
        sol_1_name,
        rotation=90,
        transform=axs[0, 0].transAxes,
        ha="center",
        va="center",
        weight="bold",
        fontsize=10,
    )
    axs[0, 0].imshow(np.asarray(Image.open(os.path.join(temp_dir, "sol_1_step_1.png"))))
    axs[0, 0].axis("off")

    axs[0, 1].text(
        0.5,
        1.1,
        step_2_name,
        transform=axs[0, 1].transAxes,
        ha="center",
        va="bottom",
        weight="bold",
        fontsize=10,
    )
    axs[0, 1].imshow(np.asarray(Image.open(os.path.join(temp_dir, "sol_1_step_2.png"))))
    axs[0, 1].axis("off")

    axs[0, 2].text(
        0.5,
        1.1,
        "Difference",
        transform=axs[0, 2].transAxes,
        ha="center",
        va="bottom",
        weight="bold",
        fontsize=10,
    )
    axs[0, 2].imshow(
        np.asarray(Image.open(os.path.join(temp_dir, "sol_1_diff_step.png")))
    )
    axs[0, 2].axis("off")

    axs[1, 0].text(
        -0.1,
        0.5,
        sol_2_name,
        rotation=90,
        transform=axs[1, 0].transAxes,
        ha="center",
        va="center",
        weight="bold",
        fontsize=10,
    )
    axs[1, 0].imshow(np.asarray(Image.open(os.path.join(temp_dir, "sol_2_step_1.png"))))
    axs[1, 0].axis("off")

    axs[1, 1].imshow(np.asarray(Image.open(os.path.join(temp_dir, "sol_2_step_2.png"))))
    axs[1, 1].axis("off")

    axs[1, 2].imshow(
        np.asarray(Image.open(os.path.join(temp_dir, "sol_2_diff_step.png")))
    )
    axs[1, 2].axis("off")

    axs[2, 0].text(
        -0.1,
        0.5,
        "Difference",
        rotation=90,
        transform=axs[2, 0].transAxes,
        ha="center",
        va="center",
        weight="bold",
        fontsize=10,
    )
    axs[2, 0].imshow(
        np.asarray(Image.open(os.path.join(temp_dir, "diff_sol_step_1.png")))
    )
    axs[2, 0].axis("off")

    axs[2, 1].imshow(
        np.asarray(Image.open(os.path.join(temp_dir, "diff_sol_step_2.png")))
    )
    axs[2, 1].axis("off")

    axs[2, 2].imshow(
        np.asarray(Image.open(os.path.join(temp_dir, "diff_total_from_sols.png")))
    )
    axs[2, 2].axis("off")

    plt.tight_layout()
    plt.subplots_adjust(**subplot_adj)

    plt.show()

    shutil.rmtree(temp_dir)


def comparing_step(data, method, subplot_adj=None, method_kwargs=None):
    """Render a 1x3 figure comparing two steps of a single solution.

    The two step fields and their difference are plotted to temporary PNG files
    via ``method`` and shown side by side. The temporary directory is removed
    afterwards.

    Parameters
    ----------
    data : dict
        Mapping ``{solution_name: {step_name: collection}}`` with exactly one
        solution holding two steps.
    method : callable
        Plotting function called as
        ``method(collection, filename=<png path>, **method_kwargs)``.
    subplot_adj : dict, optional
        Keyword arguments forwarded to
        :func:`matplotlib.pyplot.subplots_adjust`. Defaults to ``{}``.
    method_kwargs : dict, optional
        Extra keyword arguments forwarded to ``method``. Defaults to ``{}``.

    Returns
    -------
    None
    """
    if method_kwargs is None:
        method_kwargs = {}
    if subplot_adj is None:
        subplot_adj = {}
    assert len(list(data.keys())) == 1, (
        "Expecting a dict with one GRACE solution and two steps"
    )
    sol_name = list(data.keys())[0]

    step_1_name = list(data[sol_name].keys())[0]
    step_2_name = list(data[sol_name].keys())[1]

    sol_step_1 = data[sol_name][step_1_name]
    sol_step_2 = data[sol_name][step_2_name]

    temp_dir = f"Temp_plot_{random.randint(0, 10000):05d}"
    os.makedirs(temp_dir, exist_ok=True)

    method(
        sol_step_1, filename=os.path.join(temp_dir, "sol_step_1.png"), **method_kwargs
    )
    method(
        sol_step_2, filename=os.path.join(temp_dir, "sol_step_2.png"), **method_kwargs
    )

    sol_diff_step = sol_step_2 - sol_step_1
    method(
        sol_diff_step,
        filename=os.path.join(temp_dir, "sol_diff_step.png"),
        **method_kwargs,
    )

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    axs[0].text(
        0.5,
        1.1,
        step_1_name,
        transform=axs[0].transAxes,
        ha="center",
        va="bottom",
        weight="bold",
        fontsize=10,
    )
    axs[0].text(
        -0.1,
        0.5,
        sol_name,
        rotation=90,
        transform=axs[0].transAxes,
        ha="center",
        va="center",
        weight="bold",
        fontsize=10,
    )
    axs[0].imshow(np.asarray(Image.open(os.path.join(temp_dir, "sol_step_1.png"))))
    axs[0].axis("off")

    axs[1].text(
        0.5,
        1.1,
        step_2_name,
        transform=axs[1].transAxes,
        ha="center",
        va="bottom",
        weight="bold",
        fontsize=10,
    )
    axs[1].imshow(np.asarray(Image.open(os.path.join(temp_dir, "sol_step_2.png"))))
    axs[1].axis("off")

    axs[2].text(
        0.5,
        1.1,
        "Difference",
        transform=axs[2].transAxes,
        ha="center",
        va="bottom",
        weight="bold",
        fontsize=10,
    )
    axs[2].imshow(np.asarray(Image.open(os.path.join(temp_dir, "sol_diff_step.png"))))
    axs[2].axis("off")

    plt.tight_layout()
    plt.subplots_adjust(**subplot_adj)

    plt.show()

    shutil.rmtree(temp_dir)


def comparing_sol(data, method, subplot_adj=None, method_kwargs=None):
    """Render a 1x3 figure comparing two solutions on a single common step.

    The step field of each solution and their difference are plotted to
    temporary PNG files via ``method`` and shown side by side. The temporary
    directory is removed afterwards.

    Parameters
    ----------
    data : dict
        Mapping ``{solution_name: {step_name: collection}}`` with exactly two
        solutions sharing the same single step.
    method : callable
        Plotting function called as
        ``method(collection, filename=<png path>, **method_kwargs)``.
    subplot_adj : dict, optional
        Keyword arguments forwarded to
        :func:`matplotlib.pyplot.subplots_adjust`. Defaults to ``{}``.
    method_kwargs : dict, optional
        Extra keyword arguments forwarded to ``method``. Defaults to ``{}``.

    Returns
    -------
    None
    """
    if method_kwargs is None:
        method_kwargs = {}
    if subplot_adj is None:
        subplot_adj = {}
    assert len(list(data.keys())) == 2, (
        "Expecting a dict with two GRACE solutions and for each solutions one step"
    )
    sol_1_name = list(data.keys())[0]
    sol_2_name = list(data.keys())[1]

    step_1_name = list(data[sol_1_name].keys())[0]
    assert list(data[sol_2_name].keys())[0] == step_1_name, (
        "Expecting same step for each solution"
    )

    sol_1_step = data[sol_1_name][step_1_name]
    sol_2_step = data[sol_2_name][step_1_name]

    temp_dir = f"Temp_plot_{random.randint(0, 10000):05d}"
    os.makedirs(temp_dir, exist_ok=True)

    method(
        sol_1_step, filename=os.path.join(temp_dir, "sol_1_step.png"), **method_kwargs
    )
    method(
        sol_2_step, filename=os.path.join(temp_dir, "sol_2_step.png"), **method_kwargs
    )

    diff_sol_step = sol_1_step - sol_2_step
    method(
        diff_sol_step,
        filename=os.path.join(temp_dir, "diff_sol_step.png"),
        **method_kwargs,
    )

    _, axs = plt.subplots(1, 3, figsize=(15, 5))

    axs[0].text(
        -0.1,
        0.5,
        step_1_name,
        rotation=90,
        transform=axs[0].transAxes,
        ha="center",
        va="center",
        weight="bold",
        fontsize=10,
        zorder=10,
    )
    axs[0].text(
        0.5,
        1.1,
        sol_1_name,
        transform=axs[0].transAxes,
        ha="center",
        va="bottom",
        weight="bold",
        fontsize=10,
        zorder=10,
    )
    axs[0].imshow(
        np.asarray(Image.open(os.path.join(temp_dir, "sol_1_step.png"))), zorder=-10
    )
    axs[0].axis("off")

    axs[1].text(
        0.5,
        1.1,
        sol_2_name,
        transform=axs[1].transAxes,
        ha="center",
        va="bottom",
        weight="bold",
        fontsize=10,
        zorder=10,
    )
    axs[1].imshow(
        np.asarray(Image.open(os.path.join(temp_dir, "sol_2_step.png"))), zorder=-10
    )
    axs[1].axis("off")

    axs[2].text(
        0.5,
        1.1,
        "Difference",
        transform=axs[2].transAxes,
        ha="center",
        va="bottom",
        weight="bold",
        fontsize=10,
        zorder=10,
    )
    axs[2].imshow(
        np.asarray(Image.open(os.path.join(temp_dir, "diff_sol_step.png"))), zorder=-10
    )
    axs[2].axis("off")

    plt.subplots_adjust(**subplot_adj)

    plt.show()

    shutil.rmtree(temp_dir)


def ocean_rms(grace_grid_collection: GRACECollectionGrid, filename=None, show=False):
    """Plot the monthly ocean-masked RMS of the unmodelled EWH signal.

    A cubic polynomial with annual and half-annual sinusoids
    (:func:`~gracetbox.analysis.model_poly3_n_2sins`) is removed from each
    grid-point time series. The RMS of the residual over the ocean (mask built
    from ``_ocean_grid_file``, interpolated to the data grid and rounded up) is
    computed per date and displayed as a month-by-year heatmap on a logarithmic
    colour scale, with the missing dates marked.

    Parameters
    ----------
    grace_grid_collection : GRACECollectionGrid
        Gridded equivalent-water-height collection.
    filename : str or None, optional
        If given, save the figure to this path. Defaults to ``None``.
    show : bool, optional
        If ``True``, display the figure. Defaults to ``False``.

    Returns
    -------
    None
    """
    ocean_pda = pda.read_csv(_ocean_grid_file, sep=";").set_index(["lat", "lon"])
    ocean_xr = ocean_pda.to_xarray().ocean
    mask_xr = np.ceil(
        ocean_xr.interp_like(grace_grid_collection.data.ewh, method="slinear")
    )

    model_xr = grace_grid_collection.model(model_poly3_n_2sins, return_ts=True)

    rms_xr = (grace_grid_collection.data.ewh - model_xr.model) ** 2 * mask_xr
    rms_xr = np.sqrt(rms_xr.sum(dim=["lat", "lon"]) / mask_xr.sum(dim=["lat", "lon"]))
    rms_pda = rms_xr.to_dataframe(name="rms").reset_index()
    rms_pda["month"] = list(map(lambda x: x.month, rms_pda["date"].values))
    rms_pda["year"] = list(map(lambda x: x.year, rms_pda["date"].values))
    data = rms_pda.set_index(["month", "year"]).sort_index()["rms"].to_xarray()

    maxi_val = 2

    cmap = mpl.cm.BuPu.with_extremes(over="#6F0000")
    cmap = mpl.cm.Blues
    cNorm = mpl.colors.Normalize(vmin=0, vmax=maxi_val)
    cNorm = mpl.colors.LogNorm(vmin=0.1, vmax=maxi_val)

    parameters = {
        "axes.labelsize": 15,
        "axes.titlesize": 15,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
    }
    plt.rcParams.update(parameters)

    plt.figure(figsize=(7, 7))

    gs = plt.GridSpec(2, 2, width_ratios=[1, 14], height_ratios=[24, 1])
    gs.update(left=None, bottom=None, right=None, top=None, wspace=0.15, hspace=0.025)
    ax1 = plt.subplot(gs[0, :])
    ax2 = plt.subplot(gs[1, 1])
    ax3 = plt.subplot(gs[1, 0])
    axs = [ax1, ax2, ax3]

    axs[0].imshow(data, cmap=cmap, norm=cNorm)

    xticks, xlabels, xticks_minor = [], [], []
    for i, year in enumerate(data.year.values):
        if year % 2 == 0:
            xticks.append(i)
            xlabels.append(year)
        else:
            xticks_minor.append(i)
    year_min = min(data.year.values)
    year_max = max(data.year.values)

    axs[0].set_xlim((-0.5, year_max - year_min + 0.5))
    axs[0].set_xticks(xticks)
    axs[0].set_xticklabels(xlabels)
    axs[0].set_xticks(xticks_minor, minor=True)

    axs[0].set_yticks([i for i in range(len(data.month.values))])
    axs[0].set_yticklabels([calendar.month_name[val] for val in data.month.values])
    axs[0].tick_params(axis="x", labelrotation=45)

    x_missing, y_missing = [], []
    for date in grace_grid_collection.missing_date:
        x_missing.append(date.year - year_min)
        y_missing.append(date.month - 1)
    axs[0].plot(x_missing, y_missing, ls="", marker="x", color="white", ms="12")

    cb = plt.colorbar(
        mpl.cm.ScalarMappable(cmap=cmap, norm=cNorm),
        cax=axs[1],
        orientation="horizontal",
        fraction=0.1,
        extend="max",
        ticks=[0.1, 1],
    )
    cb.set_label("EWH [cm]")
    cb.set_ticks([0.1, 1])

    axs[2].set_xticks([])
    axs[2].set_xticklabels([])
    axs[2].set_yticks([])
    axs[2].set_yticklabels([])

    axs[2].text(
        0.5,
        -0.65,
        "Ø",
        horizontalalignment="center",
        verticalalignment="center",
        size=15,
    )

    plt.tight_layout()

    if filename is not None:
        plt.savefig(filename, dpi=600, bbox_inches="tight")

    if show:
        plt.show()
    plt.close()


def RCs_plot(
    grace_mssa_interp: GRACECollectionGrid,
    grace_mssa_filter: GRACECollectionGrid,
    reconstructed_components_mssa_filtering: xr.DataArray,
    singular_values_mssa_filtering: xr.DataArray,
    lon: int,
    lat: int,
) -> None:
    ## Extracting missing period
    """Plot the M-SSA reconstructed-component diagnostics at one grid point.

    The figure gathers: the M-SSA reconstruction and the M-SSA filtered time
    series (with a +/-2 sigma band and the missing-data periods shaded), an
    inset orthographic locator map, the individual reconstructed components
    (RCs), and the normalised eigenvalues together with the cumulative
    variance-reduction curve.

    Parameters
    ----------
    grace_mssa_interp : GRACECollectionGrid
        Collection after M-SSA interpolation of the missing dates.
    grace_mssa_filter : GRACECollectionGrid
        Collection after M-SSA filtering.
    reconstructed_components_mssa_filtering : xarray.DataArray
        Reconstructed components with dimensions ``date``, ``lat``, ``lon`` and
        ``rc_rank``.
    singular_values_mssa_filtering : xarray.DataArray
        Singular values with dimensions ``lat``, ``lon`` and ``rc_rank``.
    lon : int
        Longitude of the grid point, in degrees.
    lat : int
        Latitude of the grid point, in degrees.

    Returns
    -------
    None
    """
    missing_date = list(sorted(grace_mssa_interp.interpolated_date))
    period = [missing_date[0]]
    missing_date_period = []
    for i in range(1, len(missing_date)):
        if (missing_date[i] - period[-1]).days < 35:
            period.append(missing_date[i])
        else:
            missing_date_period.append(
                (
                    period[0].replace(day=1),
                    period[-1].replace(day=1)
                    + relativedelta(months=1)
                    - relativedelta(days=1),
                )
            )
            period = [missing_date[i]]

    date_min = min(grace_mssa_filter.date)
    date_max = max(grace_mssa_filter.date)

    ## Define grid and axes
    grid = plt.GridSpec(5, 2, wspace=0.1, hspace=0.2)
    fig = plt.figure(figsize=(14, 16))

    axs = []
    axs.append(plt.subplot(grid[2, 0]))
    axs.append(plt.subplot(grid[2, 1]))
    axs.append(plt.subplot(grid[3, 0], sharex=axs[0]))
    axs.append(plt.subplot(grid[3, 1], sharex=axs[1]))

    ax_tot = plt.subplot(grid[:2, :])
    ax_vp = plt.subplot(grid[4, :])

    ## Plot main graph with initial and final time series
    ax_tot.plot(
        grace_mssa_interp.data.date.values,
        grace_mssa_interp.data.sel({"lat": lat, "lon": lon}).ewh.values,
        label="M-SSA Reconstruction",
        color="tab:blue",
    )
    ax_tot.plot(
        grace_mssa_filter.data.date.values,
        grace_mssa_filter.data.sel({"lat": lat, "lon": lon}).ewh.values,
        label="M-SSA Filter",
        color="tab:red",
    )
    ax_tot.fill_between(
        grace_mssa_filter.data.date.values,
        grace_mssa_filter.data.sel({"lat": lat, "lon": lon}).ewh.values
        - 2 * grace_mssa_filter.data.sel({"lat": lat, "lon": lon}).sigma_ewh.values,
        grace_mssa_filter.data.sel({"lat": lat, "lon": lon}).ewh.values
        + 2 * grace_mssa_filter.data.sel({"lat": lat, "lon": lon}).sigma_ewh.values,
        color="tab:red",
        alpha=0.3,
        label="±2σ M-SSA Filter",
        edgecolor=None,
    )

    ax_tot.set_xlim((date_min, date_max))

    ylim = ax_tot.get_ylim()
    for i, period in enumerate(missing_date_period):
        ax_tot.fill_betweenx(
            ylim,
            period[0],
            period[1],
            color="gray",
            alpha=0.3,
            edgecolor=None,
            label="Missing Data" if i == 0 else None,
        )
    ax_tot.set_ylim(ylim)

    ax_tot.xaxis.set_minor_locator(mpl.dates.YearLocator(1))
    ax_tot.xaxis.set_major_locator(mpl.dates.YearLocator(2))

    ax_tot.set_ylabel("EWH [cm]")
    ax_tot.legend(ncol=4, frameon=False, loc="lower center")

    # Add a map to define point localization
    ymin, ymax = ax_tot.get_ylim()
    mean_last10 = np.mean(
        grace_mssa_filter.data.sel({"lat": lat, "lon": lon}).ewh.values[
            -int(
                len(grace_mssa_filter.data.sel({"lat": lat, "lon": lon}).ewh.values)
                * 0.04
            ) :
        ]
    )
    mean_first10 = np.mean(
        grace_mssa_filter.data.sel({"lat": lat, "lon": lon}).ewh.values[
            : int(
                len(grace_mssa_filter.data.sel({"lat": lat, "lon": lon}).ewh.values)
                * 0.04
            )
        ]
    )
    if mean_last10 <= mean_first10:
        rect = [0.77, 0.665, 0.3, 0.3]
    else:
        rect = [-0.07, 0.665, 0.3, 0.3]
    box = ax_tot.get_position()
    width = box.width
    height = box.height
    inax_position = ax_tot.transAxes.transform(rect[0:2])
    transFigure = fig.transFigure.inverted()
    infig_position = transFigure.transform(inax_position)
    x = infig_position[0]
    y = infig_position[1]
    width *= rect[2]
    height *= rect[3]  # <= Typo was here
    ax_map = fig.add_axes(
        [x, y, width, height], facecolor="w", projection=ccrs.Orthographic(lon, lat)
    )

    ax_map.add_feature(cartopy.feature.OCEAN, zorder=0)
    ax_map.add_feature(cartopy.feature.LAND, zorder=0, edgecolor="black")

    ax_map.set_global()

    ax_map.plot(lon, lat, "bo", markersize=10, color="C3", transform=ccrs.Geodetic())

    ## Plot the RCs
    for rc in range(reconstructed_components_mssa_filtering.shape[-1]):
        axs[rc // 2].plot(
            reconstructed_components_mssa_filtering.date.values,
            reconstructed_components_mssa_filtering.sel(
                {"lat": lat, "lon": lon, "rc_rank": rc + 1}
            ).values,
            color=f"C{rc}",
            label=f"RC {rc + 1}",
        )
    for ax_id in range(len(axs)):
        axs[ax_id].set_xlim((date_min, date_max))

        ylim = axs[ax_id].get_ylim()
        for _i, period in enumerate(missing_date_period):
            axs[ax_id].fill_betweenx(
                ylim, period[0], period[1], color="gray", alpha=0.3, edgecolor=None
            )
        axs[ax_id].set_ylim(ylim)

        axs[ax_id].xaxis.set_minor_locator(mpl.dates.YearLocator(1))
        axs[ax_id].xaxis.set_major_locator(mpl.dates.YearLocator(4))

        if ax_id % 2 == 0:
            axs[ax_id].set_ylabel("EWH [cm]")
        axs[ax_id].legend(frameon=False, ncol=2, loc="lower center")

    ## Plot eigen values and variance reduction
    eigen_values = (
        singular_values_mssa_filtering.sel({"lat": lat, "lon": lon}).values ** 2
    )
    eigen_values = eigen_values / sum(eigen_values)
    eigen_values_sum = np.array(
        [sum(eigen_values[:i]) for i in range(len(eigen_values))]
    )
    nb_cp = [i + 1 for i in range(len(eigen_values))]
    ax1_color = "tab:blue"
    ax2_color = "tab:red"

    ax_vp.scatter(nb_cp, eigen_values, color=ax1_color)
    ax_vp.set_xlabel("Component")
    ax_vp.set_ylabel("Normalized Eigenvalues")
    ax_vp.set_yscale("log")
    xticks_major, xticks_minor = [], []
    for x in range(1, eigen_values_sum.shape[0] + 1):
        if x % 10 == 0 or x == 8 or x == 1 or x % 5 == 0:
            xticks_major.append(x)
        else:
            xticks_minor.append(x)
    ax_vp.set_xticks(xticks_major)
    ax_vp.set_xticklabels(xticks_major)
    ax_vp.set_xticks(xticks_minor, minor=True)
    ax_vp.set_xticklabels([], minor=True)
    ax_vp.tick_params(axis="y", labelcolor=ax1_color)
    ylim = ax_vp.get_ylim()
    ax_vp.set_ylim([ylim[0], 1])

    ax_vp2 = ax_vp.twinx()
    ax_vp2.set_ylim([0, 1.1])
    ax_vp2.set_ylabel("Variance reduction")

    signTot = reconstructed_components_mssa_filtering.sel({"lat": lat, "lon": lon}).sum(
        axis=1
    )
    varTot = np.var(signTot)
    cp_list = [i + 1 for i in range(eigen_values_sum.shape[0])]
    reduc_var = [
        1
        - np.var(
            signTot
            - reconstructed_components_mssa_filtering.sel({"lat": lat, "lon": lon})[
                :, :cp
            ].sum(axis=1)
        )
        / varTot
        for cp in cp_list
    ]

    ax_vp2.plot(cp_list, reduc_var, color=ax2_color, ls=":")
    ax_vp2.axvline(x=8, color="darkred", alpha=0.3)
    ax_vp2.tick_params(axis="y", labelcolor=ax2_color)

    ax_vp.set_xlim((1, max(xticks_minor)))

    ## Save the figure

    plt.tight_layout()
    plt.show()


def interp_as_ref(grace_new, grace_ref):
    """Interpolate the new solution to the reference grid."""
    grace_interp = grace_new.copy()

    if grace_interp.data.lon.min() < 0 and grace_ref.data.lon.min() >= 0:
        lon_values = grace_interp.data.lon.values
        lon_values[lon_values < 0] = lon_values[lon_values < 0] % 360
        grace_interp.data = grace_interp.data.assign_coords(
            lon=lon_values
        ).drop_duplicates("lon")
    elif grace_interp.data.lon.min() >= 0 and grace_ref.data.lon.min() < 0:
        lon_values = grace_interp.data.lon.values
        lon_values[lon_values > 180] = lon_values[lon_values > 180] - 360
        grace_interp.data = grace_interp.data.assign_coords(
            lon=lon_values
        ).drop_duplicates("lon")
    grace_interp.update()

    grace_interp.data = grace_interp.data.interp(
        lat=grace_ref.data.lat,
        lon=grace_ref.data.lon,
        method="cubic",
        kwargs={"fill_value": None},
    )
    grace_interp.processing.append(
        "Interpolated to {}°E/{}°E/{}°N/{}°N {:.02f}° grid".format(
            *grace_ref.bbox, grace_ref.resolution
        )
    )

    grace_interp.update()
    return grace_interp


def fill_ts_with_nan(dates, values):
    """Resample a monthly series onto a regular monthly grid, filling gaps with NaN.

    The output grid has one entry per calendar month (dated the 15th) from
    January of the first year to December of the last year covered by ``dates``.
    A month present in ``dates`` keeps its value; a missing month gets ``nan``.

    Parameters
    ----------
    dates : sequence of datetime.date
        Dates of the input samples.
    values : array_like
        Values aligned with ``dates`` (indexed by a boolean mask, so an array is
        expected).

    Returns
    -------
    complete_dates : list of datetime.date
        The regular monthly dates.
    complete_values : list of float
        Values aligned with ``complete_dates``, ``nan`` where the month was
        missing.
    """
    complete_dates = []
    complete_values = []
    for year in range(dates[0].year, dates[-1].year + 1):
        for month in range(1, 13):
            date = datetime.date(year, month, 15)
            complete_dates.append(date)
            complete_values.append(
                float(values[dates == date])
                if date in dates and date <= max(dates) and date >= min(dates)
                else np.nan
            )
    return complete_dates, complete_values


def export_report(grace_solution_abs_dir, generate_only=False):
    """Generate (and optionally render) the processing report for one solution.

    The template notebook ``processing_report_model.ipynb`` is copied with its
    ``FILL#1`` / ``FILL#2`` placeholders replaced by the solution version and
    directory name. Unless ``generate_only`` is set, the new notebook is then
    executed with ``jupyter nbconvert``, rendered to HTML and PDF with
    ``quarto``, and every output (notebook, HTML, PDF and the associated files
    directory) is moved into ``grace_solution_abs_dir``.

    Parameters
    ----------
    grace_solution_abs_dir : str
        Absolute path of the solution directory; also the destination for the
        rendered report. Its basename is expected to embed the solution version
        as its third ``_``-separated field.
    generate_only : bool, optional
        If ``True``, only create the filled notebook and skip execution and
        rendering. Defaults to ``False``.

    Returns
    -------
    None
    """
    here_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here_dir)

    grace_solution_name = os.path.basename(grace_solution_abs_dir)
    grace_solution_version = grace_solution_name.split("_")[2]

    old_filename = "processing_report_model.ipynb"
    new_filename = f"GRACE-FO_MSSA_{grace_solution_name.replace('GRACE(-FO)_MSSA_', '')}_Processing_Report.ipynb"

    ## Read the model file
    with open(os.path.join(here_dir, old_filename)) as f:
        lines = f.readlines()

    ## Replace the solution characteristics
    for i in range(len(lines)):
        if "FILL#1" in lines[i]:  # "FILL#1" -> GRACE(-FO) M-SSA version
            lines[i] = lines[i].replace("FILL#1", grace_solution_version)
        if "FILL#2" in lines[i]:  # "FILL#2" -> directory name
            lines[i] = lines[i].replace("FILL#2", grace_solution_name)

    ## Create the new file
    with open(os.path.join(here_dir, new_filename), "w") as f:
        f.writelines(lines)

    ## Execute the notebook
    if not generate_only:
        compiling_command = (
            f"jupyter nbconvert --execute --to notebook --inplace {new_filename}"
        )
        print(compiling_command)
        os.system(compiling_command)
        print(f"{new_filename} compiled !")

    ## Export the notebook compiled in html and pdf
    if not generate_only:
        filename_html = new_filename.replace(".ipynb", ".html")
        rendering_html_command = f"quarto render {new_filename} --to html"
        print(rendering_html_command)
        os.system(rendering_html_command)
        shutil.move(
            os.path.join(here_dir, filename_html),
            os.path.join(grace_solution_abs_dir, filename_html),
        )
        print(f"{filename_html} exported !")

        filename_pdf = new_filename.replace(".ipynb", ".pdf")
        rendering_pdf_command = f"quarto render '{new_filename}' --to pdf"
        print(rendering_pdf_command)
        os.system(rendering_pdf_command)
        shutil.move(
            os.path.join(here_dir, filename_pdf),
            os.path.join(grace_solution_abs_dir, filename_pdf),
        )
        print(f"{filename_pdf} exported !")

        shutil.move(
            os.path.join(here_dir, new_filename),
            os.path.join(grace_solution_abs_dir, new_filename),
        )
        print(f"{new_filename} exported !")

        report_solution_dir = f"{grace_solution_name.replace('(', '').replace(')', '')}_Processing_Report_files"
        if report_solution_dir in os.listdir(here_dir):
            shutil.copytree(
                os.path.join(here_dir, report_solution_dir),
                os.path.join(grace_solution_abs_dir, report_solution_dir),
            )
            shutil.rmtree(os.path.join(here_dir, report_solution_dir))
            print(f"{report_solution_dir} exported !")


def is_grace_solution(abs_dir: str) -> bool:
    """Return whether a directory holds a valid GRACE(-FO) M-SSA solution.

    The directory qualifies when it exists, its name contains ``GRACE(-FO)``,
    ``MSSA`` and ``_v`` but not ``REF``, and it contains both
    ``GRACE(-FO)_MSSA.pkl`` and ``GRACE(-FO)_MSSA_noGIA.pkl``. The reason for a
    rejection is printed.

    Parameters
    ----------
    abs_dir : str
        Absolute path of the candidate directory.

    Returns
    -------
    bool
        ``True`` if the directory is a valid solution, ``False`` otherwise.
    """
    is_valid = True

    dirname = os.path.basename(abs_dir)
    if not os.path.isdir(abs_dir):
        is_valid = False
        print(f"{dirname} excluded : it's not a directory")
    elif "GRACE(-FO)" not in dirname:
        is_valid = False
        print(f"{dirname} excluded : 'GRACE(-FO)' not in name")
    elif "MSSA" not in dirname:
        is_valid = False
        print(f"{dirname} excluded : 'MSSA' not in name")
    elif "_v" not in dirname:
        is_valid = False
        print(f"{dirname} excluded : '_v' not in name")
    elif "REF" in dirname:
        is_valid = False
        print(f"{dirname} excluded : 'REF' in name")

    elif "GRACE(-FO)_MSSA.pkl" not in os.listdir(abs_dir):
        is_valid = False
        print(
            f"{dirname} excluded : 'GRACE(-FO)_MSSA.pkl' not found in directory",
            abs_dir,
            "\n",
        )
    elif "GRACE(-FO)_MSSA_noGIA.pkl" not in os.listdir(abs_dir):
        is_valid = False
        print(
            f"{dirname} excluded : : 'GRACE(-FO)_MSSA_noGIA.pkl' not found in directory"
        )

    return is_valid


def is_report_already_export(abs_dir: str) -> bool:
    """Return whether the processing report still needs to be exported.

    Despite its name, this returns ``True`` when at least one of the three
    report artefacts (``*_Processing_Report.ipynb``, ``.html``, ``.pdf``) is
    missing from ``abs_dir``, and ``False`` (printing a message) when all three
    are present.

    Parameters
    ----------
    abs_dir : str
        Absolute path of the solution directory.

    Returns
    -------
    bool
        ``True`` if at least one report artefact is missing.
    """
    is_valid = False

    sol_name = os.path.basename(abs_dir)
    report_name_ntb = "_Processing_Report.ipynb"
    report_name_html = "_Processing_Report.html"
    report_name_pdf = "_Processing_Report.pdf"

    list_dir = os.listdir(abs_dir)

    if (
        len(list(filter(lambda x: report_name_ntb in x, list_dir))) == 0
        or len(list(filter(lambda x: report_name_html in x, list_dir))) == 0
        or len(list(filter(lambda x: report_name_pdf in x, list_dir))) == 0
    ):
        is_valid = True
    else:
        print(f"{sol_name} excluded : no processing report missing")

    return is_valid
