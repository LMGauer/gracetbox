"""Gap filling of missing months by ordinary least-squares interpolation."""

import datetime
from typing import overload

import numpy as np
from tqdm.autonotebook import tqdm

from ... import GRACECollectionGrid
from ...analysis import model_poly3_n_2sins
from ...utils import (
    available_cpus,
    date_datetime2decimal_year,
    multiprocessing_context,
    worker_multi_args,
)


@overload
def interp_sin(
    grace_collection_grid: GRACECollectionGrid, tqdm_pos: int
) -> GRACECollectionGrid: ...
@overload
def interp_sin(
    grace_collection_grid: list[GRACECollectionGrid], tqdm_pos: int
) -> list[GRACECollectionGrid]: ...
def interp_sin(
    grace_collection_grid: GRACECollectionGrid | list[GRACECollectionGrid],
    tqdm_pos: int = 0,
) -> GRACECollectionGrid | list[GRACECollectionGrid]:
    """Fill the missing months of gridded EWH time series with a parametric model.

    The collection is reindexed onto a regular monthly grid (the 15th of every
    month between its first and last date). For each grid point, a third-order
    polynomial with annual and semi-annual terms
    (:func:`~gracetbox.analysis.model_poly3_n_2sins`) is fitted by ordinary least
    squares to the available values and evaluated at the missing dates; the mean
    absolute fit residual is stored as ``sigma_ewh`` for those dates. The
    interpolated dates are recorded on the returned collection and a processing
    step is appended. This is the first step of :func:`interp_mssa`.

    Parameters
    ----------
    grace_collection_grid : GRACECollectionGrid or list of GRACECollectionGrid
        Gridded collection(s) to fill. A list is processed in parallel, one
        worker per element.
    tqdm_pos : int, optional
        Vertical position of the progress bar (offset per element when a list
        is given). Default is ``0``.

    Returns
    -------
    GRACECollectionGrid or list of GRACECollectionGrid
        The evenly sampled collection(s) (same container type as the input).
    """
    if isinstance(grace_collection_grid, list):
        queue = [
            [interp_sin, (gc, tqdm_pos + i)]
            for i, gc in enumerate(grace_collection_grid)
        ]
        with multiprocessing_context().Pool(available_cpus()) as pool:
            results = list(pool.imap_unordered(worker_multi_args, queue))
        return results

    else:
        grace_collection_grid_interpolated = grace_collection_grid.copy()

        date_provided_datetime = grace_collection_grid.data.date.values
        date_provided_decimal_year = np.vectorize(date_datetime2decimal_year)(
            date_provided_datetime
        )
        date_min, date_max = min(date_provided_datetime), max(date_provided_datetime)

        date_full_datetime = []
        for year in range(date_min.year, date_max.year + 1):
            for month in range(1, 13):
                date = datetime.date(year, month, 15)
                if date >= date_min and date <= date_max:
                    date_full_datetime.append(date)

        date_full_datetime = np.array(date_full_datetime)
        date_full_decimal_year = np.vectorize(date_datetime2decimal_year)(
            date_full_datetime
        )

        date_missing_datetime = np.setdiff1d(date_full_datetime, date_provided_datetime)
        date_missing_decimal_year = np.vectorize(date_datetime2decimal_year)(
            date_missing_datetime
        )

        lat_list = list(grace_collection_grid_interpolated.data.lat.values)
        lon_list = list(grace_collection_grid_interpolated.data.lon.values)

        grace_collection_grid_interpolated.data = (
            grace_collection_grid_interpolated.data.reindex(
                date=date_full_datetime,
            )
            .sortby(["date", "lon"], ascending=True)
            .sortby("lat", ascending=False)
        )

        missing_index = np.array(
            [date in date_missing_decimal_year for date in date_full_decimal_year]
        )

        ewh_src = grace_collection_grid.data["ewh"].values
        ewh_dst = grace_collection_grid_interpolated.data["ewh"].values
        sigma_dst = grace_collection_grid_interpolated.data["sigma_ewh"].values

        n_lat = len(lat_list)
        n_lon = len(lon_list)
        for i in tqdm(
            range(n_lat),
            desc=f"Interpolating (Poly 3 + 2 Sin) : {', '.join(grace_collection_grid_interpolated.centers)}",
            position=tqdm_pos,
        ):
            for j in range(n_lon):
                raw_series = ewh_src[:, i, j]
                _, model = model_poly3_n_2sins(raw_series, date_provided_decimal_year)

                pred_full = model(date_full_decimal_year)
                residuals = raw_series - pred_full[~missing_index]
                sigma_val = np.nanmean(np.abs(residuals))

                ewh_dst[missing_index, i, j] = pred_full[missing_index]
                sigma_dst[missing_index, i, j] = sigma_val

        grace_collection_grid_interpolated.data = (
            grace_collection_grid_interpolated.data.astype(float)
        )
        grace_collection_grid_interpolated.interpolated_date = sorted(
            set(date_missing_datetime)
        )
        grace_collection_grid_interpolated.processing.append(
            "Interpolated missing data (Poly 3 + 2 Sin)"
        )
        grace_collection_grid_interpolated.update()

        return grace_collection_grid_interpolated
