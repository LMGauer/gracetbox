"""Scaling of formal errors to the empirical scatter of the residuals."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import numpy as np
import pandas as pda
import xarray as xr

from ..analysis import model_poly3_n_2sins
from ..config import _ocean_grid_file

if TYPE_CHECKING:
    from .. import GRACECollectionGrid


@overload
def scale_formal_error(
    grace_collection_grid: GRACECollectionGrid,
) -> GRACECollectionGrid: ...
@overload
def scale_formal_error(
    grace_collection_grid: list[GRACECollectionGrid],
) -> list[GRACECollectionGrid]: ...
def scale_formal_error(
    grace_collection_grid: GRACECollectionGrid | list[GRACECollectionGrid],
) -> GRACECollectionGrid | list[GRACECollectionGrid]:
    """Rescale the formal errors of a gridded collection over the ocean.

    A degree-3 polynomial with annual and semi-annual sinusoids
    (:func:`~gracetbox.analysis.model_poly3_n_2sins`) is removed from every
    grid-point time series. The root-mean-square of the resulting residual
    signal over the ocean is compared, per date, to the root-mean-square formal
    error over the same area, and the ratio (clipped to a minimum of 1) is used
    to scale ``sigma_ewh``. A processing step is appended to the returned
    collection.

    Parameters
    ----------
    grace_collection_grid : GRACECollectionGrid or list of GRACECollectionGrid
        Gridded equivalent-water-height collection(s) to process. A list is
        processed element-wise.

    Returns
    -------
    GRACECollectionGrid or list of GRACECollectionGrid
        The collection(s) with scaled ``sigma_ewh`` (same container type as the
        input).
    """
    if isinstance(grace_collection_grid, list):
        return [
            scale_formal_error(grace_collection)
            for grace_collection in grace_collection_grid
        ]

    else:
        # 1. Read ocean csv file and convert to xarray
        ocean_pda = pda.read_csv(_ocean_grid_file, sep=";").set_index(["lat", "lon"])
        ocean_xr = ocean_pda.to_xarray()

        # 2. Interpolate ocean grid on the same grid than the GRACE/-FO data and round to 1
        ocean_interp_xr = ocean_xr.interp_like(
            grace_collection_grid.data.ewh, method="slinear"
        )
        ocean_interp_xr = np.ceil(ocean_interp_xr)

        # 3. Remove a degree-3 polynomial + annual and semi-annual terms from the GRACE/-FO data time series to access the residual signal in the ocean
        model_xr = grace_collection_grid.model(
            model_method=model_poly3_n_2sins, return_ts=True
        )
        unmodelled_xr = grace_collection_grid.data.ewh - model_xr.model

        # _plot_map_cartopy(unmodelled_xr.sel({'date':datetime.date(2005, 7, 15)}), vmin=-2, vmax=2, show=True)
        # print(unmodelled_xr)

        # 4. Compute the mean ocean residual signal for each date
        mean_ocean_value = np.sqrt(
            (unmodelled_xr**2 * ocean_interp_xr).sum(dim=["lat", "lon"])
            / ocean_interp_xr.sum(dim=["lat", "lon"])
        )

        # 5. Compute the mean formal error in the same location
        mean_sigma_value = np.sqrt(
            (grace_collection_grid.data.sigma_ewh**2 * ocean_interp_xr).sum(
                dim=["lat", "lon"]
            )
            / ocean_interp_xr.sum(dim=["lat", "lon"])
        )

        # 6. Compute the scaling factor = mean residual ocean / mean formal error (1 scaling factor per month)
        scaling_factor = mean_ocean_value.ocean / mean_sigma_value.ocean
        scaling_factor = scaling_factor.where(
            scaling_factor >= 1, 1
        )  # Formal error are minimal error

        # 7. Scale the formal error with the scaling factor computed
        ewh_xr = (grace_collection_grid.data.ewh).rename("ewh")
        sigma_ewh_scaled_xr = (
            grace_collection_grid.data.sigma_ewh * scaling_factor
        ).rename("sigma_ewh")
        grace_collection_grid.data = xr.merge((ewh_xr, sigma_ewh_scaled_xr))

        grace_collection_grid.processing.append(
            "Scale formal error on residual oceanic signal"
        )

        return grace_collection_grid
