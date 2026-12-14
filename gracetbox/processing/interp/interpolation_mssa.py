"""Temporal gap filling with iterative M-SSA (Gauer et al., 2023, Sect. 3.3)."""

from __future__ import annotations

from copy import deepcopy
from typing import overload

import numpy as np
import xarray as xr
from tqdm.autonotebook import tqdm

from ... import GRACECollectionGrid
from ...utils import _mssa_inner_batch
from .interpolation_sin import interp_sin


@overload
def interp_mssa(
    grace_collection_grid: list[GRACECollectionGrid],
    window_size: int | None,
    n_components: int,
    n_sigma: int | None,
    mssa_backend: str,
) -> tuple[
    list[GRACECollectionGrid], list[GRACECollectionGrid], list[GRACECollectionGrid]
]: ...
@overload
def interp_mssa(
    grace_collection_grid: GRACECollectionGrid,
    window_size: int | None,
    n_components: int,
    n_sigma: int | None,
    mssa_backend: str,
) -> tuple[GRACECollectionGrid, GRACECollectionGrid, GRACECollectionGrid]: ...
def interp_mssa(
    grace_collection_grid: list[GRACECollectionGrid] | GRACECollectionGrid,
    window_size: int | None,
    n_components: int,
    n_sigma: int | None = 3,
    mssa_backend: str = "auto",
) -> (
    tuple[
        list[GRACECollectionGrid], list[GRACECollectionGrid], list[GRACECollectionGrid]
    ]
    | tuple[GRACECollectionGrid, GRACECollectionGrid, GRACECollectionGrid]
):
    """Fill the gaps of gridded EWH time series with iterative M-SSA.

    The EWH time series of all the collections (one per processing centre in
    Gauer et al., 2023) are processed jointly as M-SSA channels, so that
    missing months are rebuilt from the signal common to all the solutions.
    The three steps are:

    1. Ordinary least-squares interpolation: gaps are filled with a third-order
       polynomial plus annual and semi-annual terms (:func:`interp_sin`), giving
       evenly sampled time series.
    2. Outlier detection, when ``n_sigma`` is not ``None``: at every grid point,
       the mean M-SSA reconstruction of all the solutions is computed, and
       values departing from it by more than ``n_sigma`` times its standard
       deviation are replaced by it (:func:`_sigma_mssa_filter_inner`).
       Otherwise this step is a plain copy of step 1.
    3. Iterative M-SSA: the values at the missing dates are replaced by the sum
       of the first ``n_components`` reconstructed components (RCs) until
       convergence (:func:`_interp_mssa_inner`).

    Gauer et al. (2023) use ``window_size=None`` (M = N/2),
    ``n_components=8`` and ``n_sigma=3``. Each step appends its own processing step to the collections
    it returns.

    Parameters
    ----------
    grace_collection_grid : GRACECollectionGrid or list of GRACECollectionGrid
        Gridded collection(s) to fill. Several collections are handled jointly
        as additional M-SSA channels.
    window_size : int or None
        M-SSA window size M, in number of dates. When ``None``, half the number
        of dates is used.
    n_components : int
        Number of RCs summed to form the reconstruction.
    n_sigma : int or None, optional
        Outlier threshold, in standard deviations of the mean M-SSA
        reconstruction. When ``None``, outlier detection is skipped. Default is
        ``3``.
    mssa_backend : str, optional
        M-SSA backend selector passed through to the solver (e.g. ``"auto"``,
        ``"numpy"``, ``"torch_cpu"``, ``"torch_gpu"``, ``"pymssa"``). Default is
        ``"auto"``.

    Returns
    -------
    tuple
        The 3-tuple ``(interpolated_sin, filtered_sigma, interpolated_mssa)``
        holding the outputs of the three steps above. Each element is a
        ``GRACECollectionGrid`` when a single collection is passed, or a list of
        ``GRACECollectionGrid`` when a list is passed.
    """
    if isinstance(grace_collection_grid, GRACECollectionGrid):
        steps = interp_mssa(
            [grace_collection_grid],
            window_size=window_size,
            n_components=n_components,
            n_sigma=n_sigma,
            mssa_backend=mssa_backend,
        )
        return steps[0][0], steps[1][0], steps[2][0]

    elif isinstance(grace_collection_grid, list):
        grace_collection_grid_interpolated_sin = interp_sin(
            grace_collection_grid, tqdm_pos=0
        )

        if n_sigma is not None:
            grace_collection_grid_filtered_sigma = _sigma_mssa_filter_inner(
                grace_collection_grid_interpolated_sin,
                window_size=window_size,
                n_components=n_components,
                n_sigma=n_sigma,
                mssa_backend=mssa_backend,
            )
        else:
            grace_collection_grid_filtered_sigma = deepcopy(
                grace_collection_grid_interpolated_sin
            )

        grace_collection_grid_interpolated_mssa = _interp_mssa_inner(
            grace_collection_grid_filtered_sigma,
            window_size=window_size,
            n_components=n_components,
            mssa_backend=mssa_backend,
        )

        return (
            grace_collection_grid_interpolated_sin,
            grace_collection_grid_filtered_sigma,
            grace_collection_grid_interpolated_mssa,
        )


@overload
def _sigma_mssa_filter_inner(
    grace_collection_grid: list[GRACECollectionGrid],
    window_size: int | None,
    n_components: int,
    n_sigma: int,
    mssa_backend: str,
) -> list[GRACECollectionGrid]: ...
@overload
def _sigma_mssa_filter_inner(
    grace_collection_grid: GRACECollectionGrid,
    window_size: int | None,
    n_components: int,
    n_sigma: int,
    mssa_backend: str,
) -> GRACECollectionGrid: ...
def _sigma_mssa_filter_inner(
    grace_collection_grid: list[GRACECollectionGrid] | GRACECollectionGrid,
    window_size: int | None,
    n_components: int,
    n_sigma: int = 3,
    mssa_backend: str = "auto",
) -> list[GRACECollectionGrid] | GRACECollectionGrid:
    """Detect and replace outliers using the mean M-SSA reconstruction.

    At every grid point, M-SSA is applied jointly to the time series of all the
    collections and the mean of their reconstructions is computed. Values
    departing from that mean by more than ``n_sigma`` times its standard
    deviation are flagged as outliers and replaced by it; their ``sigma_ewh``
    becomes the absolute difference. The outlier mask is stored in
    ``outliers_date`` and a processing step is appended.

    Parameters
    ----------
    grace_collection_grid : GRACECollectionGrid or list of GRACECollectionGrid
        Evenly sampled collection(s), trimmed to their common date range.
    window_size : int or None
        M-SSA window size; half the number of dates when ``None``.
    n_components : int
        Number of reconstructed components summed.
    n_sigma : int, default 3
        Outlier threshold, in standard deviations.
    mssa_backend : str, default "auto"
        M-SSA backend selector.

    Returns
    -------
    GRACECollectionGrid or list of GRACECollectionGrid
        The collection(s) with outliers replaced.
    """
    if isinstance(grace_collection_grid, GRACECollectionGrid):
        return _sigma_mssa_filter_inner(
            [grace_collection_grid],
            window_size=window_size,
            n_components=n_components,
            n_sigma=n_sigma,
            mssa_backend=mssa_backend,
        )[0]

    # --- common date range ---
    date_min = max(gc.data.date.min() for gc in grace_collection_grid)
    date_max = min(gc.data.date.max() for gc in grace_collection_grid)
    grace_collection_grid_list_filtered = [
        gc[date_min:date_max] for gc in grace_collection_grid
    ]

    n_dataset = len(grace_collection_grid_list_filtered)
    n_date = len(grace_collection_grid_list_filtered[0].data.date)
    lat_list = grace_collection_grid_list_filtered[0].data.lat.values.tolist()
    lon_list = grace_collection_grid_list_filtered[0].data.lon.values.tolist()
    n_lat = len(lat_list)
    n_lon = len(lon_list)

    ewh_arrays = [gc.data["ewh"].values for gc in grace_collection_grid_list_filtered]
    sigma_arrays = [
        gc.data["sigma_ewh"].values for gc in grace_collection_grid_list_filtered
    ]

    outliers_date = np.full((n_dataset, n_date, n_lat, n_lon), False)

    # --- loop over spatial pixels: batch by latitude row ---
    for i in tqdm(
        range(n_lat),
        smoothing=0,
        desc=f"Filtering outliers using M-SSA (sigma={n_sigma})",
    ):
        data_row = [
            np.column_stack([ewh_arrays[k][:, i, j] for k in range(n_dataset)])
            for j in range(n_lon)
        ]

        row_results = _mssa_inner_batch(
            data_row,
            window_size,
            n_components,
            return_components=False,
            backend=mssa_backend,
        )

        for j, rcs_sum in enumerate(row_results):
            data = data_row[j]
            ts_mean_recon = rcs_sum.mean(axis=0)
            sigma = np.std(ts_mean_recon)
            ts_mean_recon_max = ts_mean_recon - n_sigma * sigma
            ts_mean_recon_min = ts_mean_recon + n_sigma * sigma

            for k in range(n_dataset):
                mask = (data[:, k] < ts_mean_recon_max) | (
                    data[:, k] > ts_mean_recon_min
                )
                if mask.any():
                    outliers_date[k][:, i, j] = mask
                    ewh_arrays[k][mask, i, j] = ts_mean_recon[mask]
                    sigma_arrays[k][mask, i, j] = np.abs(
                        data[mask, k] - ts_mean_recon[mask]
                    )

    # --- store outliers mask and update processing ---
    for k, gc in enumerate(grace_collection_grid_list_filtered):
        gc.outliers_date = xr.DataArray(
            outliers_date[k],
            dims=["date", "lat", "lon"],
            coords={"date": gc.data.date, "lat": gc.data.lat, "lon": gc.data.lon},
        ).rename("_".join([gc.type, gc.name]))
        gc.processing.append(f"Outliers filtered using M-SSA (sigma={n_sigma})")
        gc.update()

    return grace_collection_grid_list_filtered


@overload
def _interp_mssa_inner(
    grace_collection_grid: list[GRACECollectionGrid],
    window_size: int | None,
    n_components: int,
    mssa_backend: str,
) -> list[GRACECollectionGrid]: ...
@overload
def _interp_mssa_inner(
    grace_collection_grid: GRACECollectionGrid,
    window_size: int | None,
    n_components: int,
    mssa_backend: str,
) -> GRACECollectionGrid: ...
def _interp_mssa_inner(
    grace_collection_grid: list[GRACECollectionGrid] | GRACECollectionGrid,
    window_size: int | None,
    n_components: int,
    mssa_backend: str = "auto",
) -> list[GRACECollectionGrid] | GRACECollectionGrid:
    """Replace the missing dates by iterative M-SSA reconstruction.

    At every grid point, M-SSA is applied jointly to the time series of all the
    collections, and the values at the interpolated (missing) dates are replaced
    by the sum of the first ``n_components`` reconstructed components. The
    iteration stops, for each grid point, after 100 iterations or when the
    convergence criterion of Gauer et al. (2023, Eq. 2), the normalised change of
    the filled values between two iterations, falls below 0.1 or changes by
    less than 0.05 % between iterations. The ``sigma_ewh`` of the filled values
    is increased by their absolute change from the initial interpolation, and a
    processing step is appended.

    Parameters
    ----------
    grace_collection_grid : GRACECollectionGrid or list of GRACECollectionGrid
        Evenly sampled collection(s) whose ``interpolated_date`` lists the
        missing dates.
    window_size : int or None
        M-SSA window size; half the number of dates when ``None``.
    n_components : int
        Number of reconstructed components summed.
    mssa_backend : str, default "auto"
        M-SSA backend selector.

    Returns
    -------
    GRACECollectionGrid or list of GRACECollectionGrid
        The gap-filled collection(s), trimmed to their common date range.
    """
    if isinstance(grace_collection_grid, GRACECollectionGrid):
        return _interp_mssa_inner(
            [grace_collection_grid],
            window_size=window_size,
            n_components=n_components,
            mssa_backend=mssa_backend,
        )[0]

    # --- prepare common date range and copy collections ---
    date_min = max([gc.data.date.min() for gc in grace_collection_grid])
    date_max = min([gc.data.date.max() for gc in grace_collection_grid])
    grace_collection_grid_list_filtered = [
        gc.copy()[date_min:date_max] for gc in grace_collection_grid
    ]

    n_dataset = len(grace_collection_grid_list_filtered)
    # create boolean missing index per dataset: shape (n_dataset, n_date)
    missing_date_index_per_dataset = np.array(
        [
            np.array(
                [date in gc.interpolated_date for date in gc.data.date.values],
                dtype=bool,
            )
            for gc in grace_collection_grid_list_filtered
        ]
    )

    # use actual lat/lon coordinates instead of i,j indices
    lat_list = grace_collection_grid_list_filtered[0].data.lat.values
    lon_list = grace_collection_grid_list_filtered[0].data.lon.values
    n_lat = len(lat_list)
    n_lon = len(lon_list)

    ewh_arrays = [gc.data["ewh"].values for gc in grace_collection_grid_list_filtered]
    sigma_arrays = [
        gc.data["sigma_ewh"].values for gc in grace_collection_grid_list_filtered
    ]

    missing_any = np.any(missing_date_index_per_dataset, axis=0)

    for i in tqdm(
        range(n_lat), desc="Interpolating missing data with M-SSA", smoothing=0
    ):
        # Build initial data arrays for the whole row
        data_row = [
            np.column_stack([ewh_arrays[k][:, i, j] for k in range(n_dataset)])
            for j in range(n_lon)
        ]
        data_initial_row = [d.copy() for d in data_row]

        # Per-pixel convergence state
        deviation_prev_row = [100.0] * n_lon
        deviation_row = [99.0] * n_lon
        active = list(range(n_lon))  # pixels not yet converged

        for _ in range(100):
            if not active:
                break

            active_data = [data_row[j] for j in active]
            active_results = _mssa_inner_batch(
                active_data,
                window_size,
                n_components,
                return_components=False,
                backend=mssa_backend,
            )

            still_active = []
            for idx, j in enumerate(active):
                rcs_sum = active_results[idx]
                data_previous = data_row[j].copy()
                deviation_prev_row[j] = deviation_row[j]

                for k in range(n_dataset):
                    missing_idx = missing_date_index_per_dataset[k]
                    if missing_idx.any():
                        data_row[j][missing_idx, k] = rcs_sum[k, missing_idx]

                changed_data = data_previous[missing_any, :].ravel()
                changed_data_new = data_row[j][missing_any, :].ravel()
                norm = np.std(changed_data) * np.std(changed_data_new)
                norm = norm if norm != 0 else 1.0
                deviation_row[j] = np.sqrt(
                    np.sum((changed_data - changed_data_new) ** 2) / norm
                )

                if (deviation_row[j] >= 0.1) and (
                    abs(
                        (deviation_prev_row[j] - deviation_row[j])
                        / deviation_prev_row[j]
                    )
                    > 5e-4
                ):
                    still_active.append(j)

            active = still_active

        # Write back results for the row
        for j in range(n_lon):
            for k in range(n_dataset):
                missing_idx = missing_date_index_per_dataset[k]
                if missing_idx.any():
                    ewh_arrays[k][missing_idx, i, j] = data_row[j][missing_idx, k]
                    sigma_vals = np.abs(
                        data_row[j][missing_idx, k]
                        - data_initial_row[j][missing_idx, k]
                    )
                    sigma_arrays[k][missing_idx, i, j] += sigma_vals

    # update processing
    for gc in grace_collection_grid_list_filtered:
        gc.processing.append(
            f"Interpolated using M-SSA (M={window_size} NComp={n_components})"
        )
        gc.update()

    return grace_collection_grid_list_filtered
