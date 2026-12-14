"""Spatio-temporal filtering of EWH grids with M-SSA (Gauer et al., 2023, Sect. 3.4)."""

from __future__ import annotations

from typing import cast, overload

import numpy as np
import xarray as xr
from tqdm.autonotebook import tqdm

from ... import GRACECollectionGrid
from ...utils import _mssa_inner_batch


@overload
def apply_mssa_filter(
    grace_collection_grid: GRACECollectionGrid,
    window_size: int | None,
    n_components: int,
    n_neigh: int,
    dist_neigh: int,
    return_components: bool,
    mssa_backend: str,
) -> GRACECollectionGrid | tuple[GRACECollectionGrid, xr.DataArray, xr.DataArray]: ...
@overload
def apply_mssa_filter(
    grace_collection_grid: list[GRACECollectionGrid],
    window_size: int | None,
    n_components: int,
    n_neigh: int,
    dist_neigh: int,
    return_components: bool,
    mssa_backend: str,
) -> (
    list[GRACECollectionGrid]
    | tuple[list[GRACECollectionGrid], list[xr.DataArray], xr.DataArray]
): ...
def apply_mssa_filter(
    grace_collection_grid: GRACECollectionGrid | list[GRACECollectionGrid],
    window_size: int | None,
    n_components: int,
    n_neigh: int,
    dist_neigh: int,
    return_components: bool = False,
    mssa_backend: str = "auto",
) -> (
    GRACECollectionGrid
    | list[GRACECollectionGrid]
    | tuple[GRACECollectionGrid, xr.DataArray, xr.DataArray]
    | tuple[list[GRACECollectionGrid], list[xr.DataArray], xr.DataArray]
):
    """Filter gridded EWH time series with M-SSA and their same-latitude neighbours.

    Multichannel Singular Spectrum Analysis (M-SSA) is applied, at every grid
    point, to the EWH time series of the point and of ``n_neigh`` neighbouring
    time series on each side (east and west, at the same latitude,
    ``dist_neigh`` grid steps apart). The time series is rebuilt from the sum of
    the first ``n_components`` reconstructed components (RCs): only the signal
    common to neighbouring time series is kept, which removes spatially
    uncorrelated noise such as the residual North-South stripes.
    Gauer et al. (2023) average the gap-filled solutions of the processing
    centres first, then use
    ``window_size=13``, ``n_components=8``, ``n_neigh=3`` and neighbours 2°
    apart on a 1° grid.

    The ``ewh`` field of each collection is replaced by its reconstruction and
    a processing step is appended. Several collections are first trimmed to
    their common date range and filtered jointly as additional channels.

    Parameters
    ----------
    grace_collection_grid : GRACECollectionGrid or list of GRACECollectionGrid
        Evenly sampled (gap-filled) gridded collection(s) to filter.
    window_size : int or None
        M-SSA window size M, in number of dates. When ``None``, half the number
        of dates is used.
    n_components : int
        Number of RCs summed to form the filtered signal.
    n_neigh : int
        Number of neighbouring time series taken on each side (in longitude) of
        every grid point.
    dist_neigh : int
        Spacing, in grid steps, between a grid point and each of its
        neighbours.
    return_components : bool, optional
        If ``True``, also return the per-point RCs and the singular values.
        Default is ``False``.
    mssa_backend : str, optional
        M-SSA backend selector passed through to the solver (e.g. ``"auto"``,
        ``"numpy"``, ``"torch_cpu"``, ``"torch_gpu"``, ``"pymssa"``). Default is
        ``"auto"``.

    Returns
    -------
    GRACECollectionGrid or list of GRACECollectionGrid
        The filtered collection(s), when ``return_components`` is ``False``
        (same container type as the input).
    tuple
        When ``return_components`` is ``True``, a 3-tuple
        ``(filtered, rcomponents, singular_values)`` where ``rcomponents`` has a
        trailing ``rc_rank`` dimension and ``singular_values`` is an
        ``xarray.DataArray`` over ``("lat", "lon", "rc_rank")``. For a list
        input, ``filtered`` and ``rcomponents`` are lists.
    """
    if isinstance(grace_collection_grid, GRACECollectionGrid):
        if return_components:
            nested = cast(
                tuple[list[GRACECollectionGrid], list[xr.DataArray], xr.DataArray],
                apply_mssa_filter(
                    [grace_collection_grid],
                    window_size=window_size,
                    n_components=n_components,
                    n_neigh=n_neigh,
                    dist_neigh=dist_neigh,
                    return_components=return_components,
                    mssa_backend=mssa_backend,
                ),
            )
            (
                grace_collection_grid_list_mssa_filter,
                rcomponents_list,
                singular_values,
            ) = nested
            return (
                grace_collection_grid_list_mssa_filter[0],
                cast(xr.DataArray, rcomponents_list[0]),
                cast(xr.DataArray, singular_values),
            )
        else:
            return apply_mssa_filter(
                [grace_collection_grid],
                window_size=window_size,
                n_components=n_components,
                n_neigh=n_neigh,
                dist_neigh=dist_neigh,
                return_components=return_components,
                mssa_backend=mssa_backend,
            )[0]

    elif isinstance(grace_collection_grid, list):
        n_dataset = len(grace_collection_grid)
        if n_dataset == 0:
            raise ValueError("grace_collection_grid must contain at least one dataset")

        date_min = max(
            [
                grace_collection.data.date.min()
                for grace_collection in grace_collection_grid
            ]
        )
        date_max = min(
            [
                grace_collection.data.date.max()
                for grace_collection in grace_collection_grid
            ]
        )
        grace_collection_grid_list_mssa_filter = [
            grace_collection.copy()[date_min:date_max]
            for grace_collection in grace_collection_grid
        ]

        n_dates = grace_collection_grid_list_mssa_filter[0].data.date.size
        n_lat = grace_collection_grid_list_mssa_filter[0].data.lat.size
        n_lon = grace_collection_grid_list_mssa_filter[0].data.lon.size

        ws = n_dates // 2 if window_size is None else window_size
        n = n_dates - ws + 1
        k_channels = (2 * n_neigh + 1) * n_dataset
        n_rcs_effective = min(k_channels * ws, n)

        date_list = grace_collection_grid_list_mssa_filter[0].data.date.values.tolist()
        lat_list = grace_collection_grid_list_mssa_filter[0].data.lat.values.tolist()
        lon_list = grace_collection_grid_list_mssa_filter[0].data.lon.values.tolist()

        ewh_arrays = [
            gc.data["ewh"].values for gc in grace_collection_grid_list_mssa_filter
        ]

        singular_values: xr.DataArray | None = None
        if return_components:
            n_effective_components = min(n_components, n_rcs_effective)
            empty_rc_array = xr.DataArray(
                np.zeros((n_dates, n_lat, n_lon, n_effective_components)),
                dims=("date", "lat", "lon", "rc_rank"),
                coords={
                    "date": date_list,
                    "lat": lat_list,
                    "lon": lon_list,
                    "rc_rank": [i + 1 for i in range(n_effective_components)],
                },
            )
            rcomponents_list = [empty_rc_array.copy() for _ in grace_collection_grid]

            n_singular_values = n_effective_components
            singular_values = xr.DataArray(
                np.zeros((n_lat, n_lon, n_singular_values)),
                dims=("lat", "lon", "rc_rank"),
                coords={
                    "lat": lat_list,
                    "lon": lon_list,
                    "rc_rank": [i + 1 for i in range(n_singular_values)],
                },
            )

        else:
            empty_rc_array = xr.DataArray(
                np.zeros((n_dates, n_lat, n_lon)),
                dims=("date", "lat", "lon"),
                coords={"date": date_list, "lat": lat_list, "lon": lon_list},
            )
            rcomponents_list = [empty_rc_array.copy() for _ in grace_collection_grid]

        for i in tqdm(
            range(n_lat), desc="Spatio-temporal filter using M-SSA", smoothing=0
        ):
            # Build data list for the entire latitude row
            data_row = []
            for j in range(n_lon):
                data = []
                for j_neigh in range(-n_neigh, n_neigh + 1):
                    j_p = (j + j_neigh * dist_neigh) % n_lon
                    for k in range(n_dataset):
                        data.append(ewh_arrays[k][:, i, j_p])
                data_row.append(np.vstack(data).T)  # (T, K)

            # Batch MSSA call for the row
            row_results = _mssa_inner_batch(
                data_row,
                window_size,
                n_components,
                return_components=return_components,
                backend=mssa_backend,
            )

            for j, result in enumerate(row_results):
                if return_components:
                    rcs, svs = result
                    rcs_sum = rcs.sum(axis=2)

                    assert singular_values is not None
                    n_svs = min(singular_values.data.shape[2], svs.shape[0])
                    singular_values.data[i, j, :n_svs] = svs[:n_svs]
                    for k in range(n_dataset):
                        n_rcs_out = min(rcomponents_list[k].data.shape[3], rcs.shape[2])
                        rcomponents_list[k].data[:, i, j, :n_rcs_out] = rcs[
                            n_dataset * n_neigh + k, :, :n_rcs_out
                        ]

                else:
                    rcs_sum = result

                for k in range(n_dataset):
                    # sigma_arrays[k][:, i, j] += np.abs(ewh_arrays[k][:, i, j] - rcs_sum[n_dataset*n_neigh + k, :])
                    ewh_arrays[k][:, i, j] = rcs_sum[n_dataset * n_neigh + k, :]

        for grace_collection in grace_collection_grid_list_mssa_filter:
            grace_collection.processing.append(
                f"MSSA Filter (M={window_size} NComp={n_components})"
            )
            grace_collection.update()

        if return_components:
            assert singular_values is not None
            return (
                grace_collection_grid_list_mssa_filter,
                rcomponents_list,
                singular_values,
            )
        else:
            return grace_collection_grid_list_mssa_filter
