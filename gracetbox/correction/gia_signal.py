"""Glacial isostatic adjustment (GIA) correction.

Reads a GIA model and removes its signal, spread over the dates of a
collection, from spherical-harmonic or gridded data.
"""

from __future__ import annotations

import datetime
import os
from typing import TYPE_CHECKING, overload
from urllib.error import URLError

import xarray as xr

from ..config import cache_dir
from ..grid import grid180to360, grid360to180
from ..utils import date_datetime2decimal_year, download_data, read_solutions_ini

if TYPE_CHECKING:
    from .. import GRACECollectionGrid

here_dir = os.path.dirname(os.path.abspath(__file__))
gia_correction_url_file = os.path.join(here_dir, "GIA_corrections.ini")


@overload
def correct_for_gia(
    grace_collection_grid: GRACECollectionGrid,
    gia_model: str = ...,
    verbose: bool = ...,
) -> GRACECollectionGrid: ...
@overload
def correct_for_gia(
    grace_collection_grid: list[GRACECollectionGrid],
    gia_model: str = ...,
    verbose: bool = ...,
) -> list[GRACECollectionGrid]: ...
def correct_for_gia(
    grace_collection_grid: GRACECollectionGrid | list[GRACECollectionGrid],
    gia_model: str = "PELTIER",
    verbose: bool = True,
) -> GRACECollectionGrid | list[GRACECollectionGrid]:
    """Remove a glacial isostatic adjustment (GIA) trend from a gridded collection.

    The GIA model grid is downloaded to the cache if needed (from the URLs
    listed in ``GIA_corrections.ini``), regridded to the collection grid, and
    its linear-in-time contribution is subtracted from ``ewh``. The associated
    uncertainty is combined in quadrature into ``sigma_ewh``. A processing step
    recording the GIA model identifier is appended to the returned collection.

    Parameters
    ----------
    grace_collection_grid : GRACECollectionGrid or list of GRACECollectionGrid
        Gridded equivalent-water-height collection(s) to correct. A list is
        processed element-wise.
    gia_model : str, optional
        Name of the GIA model to apply, matched case-insensitively against the
        available models (e.g. ``"PELTIER"``, ``"CARON"``, ``"WAHR"``). Several
        models joined with ``"+"`` (e.g. ``"CARON+PELTIER"``) are averaged, and
        their inter-model spread is used as the correction uncertainty. If the
        requested model is not available, the first available one is used.
        Default is ``"PELTIER"``.
    verbose : bool, optional
        Currently unused. Default is ``True``.

    Returns
    -------
    GRACECollectionGrid or list of GRACECollectionGrid
        The GIA-corrected collection(s) (same container type as the input).
    """
    if isinstance(grace_collection_grid, list):
        return [
            correct_for_gia(grace_collection, gia_model=gia_model, verbose=verbose)
            for grace_collection in grace_collection_grid
        ]

    else:
        grace_collection_grid_corr = grace_collection_grid.copy()

        gia_corrections = read_solutions_ini(gia_correction_url_file)

        gia_files = list(
            filter(lambda x: "Tellus_GIA_L3" in x and "nc" in x, os.listdir(cache_dir))
        )

        if len(gia_files) <= 3:
            for gia_correction in gia_corrections:
                try:
                    download_data(gia_corrections[gia_correction], cache_dir)
                except URLError:
                    print(
                        f"Error: {gia_correction} not found or unacessible on the server."
                    )
        gia_corrections_dict = {}
        gia_files = list(
            filter(
                lambda x: "Tellus_GIA_L3" in x and x.endswith(".nc"),
                os.listdir(cache_dir),
            )
        )
        for gia_file in gia_files:
            gia_author = gia_file.split("_")[3]
            if "CARON" in gia_author:
                gia_author = "CARON"
            elif "PELTIER" in gia_author:
                gia_author = "PELTIER"
            elif "WAHR" in gia_author:
                gia_author = "WAHR"

            gia_size = 0
            if "1-DEG" in gia_file:
                gia_size = 1
            elif "0.5-DEG" in gia_file:
                gia_size = 0.5

            if gia_size != 0:
                gia_corrections_dict[f"{gia_author}"] = os.path.join(
                    cache_dir, gia_file
                )

        gia_model = gia_model.upper()
        is_multi_correction = False
        if "+" in gia_model and all(
            [x in gia_corrections_dict for x in gia_model.split("+")]
        ):
            is_multi_correction = True
        elif gia_model not in gia_corrections_dict:
            print(
                f"GIA Model {gia_model} not founded in: {','.join(gia_corrections_dict.keys())}."
            )
            gia_model = list(gia_corrections_dict.keys())[0]

        def fix_coordinates(gia_data_xr, grace_collection_grid):
            if (
                (
                    grace_collection_grid.data.lon.max() > 180
                    and grace_collection_grid.data.lon.min() >= 0
                )
                and (gia_data_xr.lon.max() <= 180 and gia_data_xr.lon.min() < 0)
            ):  # data indexed on 0 to 360 longitude grids and GIA correction on -180 to 180 ones
                gia_data_xr = grid180to360(gia_data_xr)
            elif (
                (
                    grace_collection_grid.data.lon.max() <= 180
                    and grace_collection_grid.data.lon.min() < 0
                )
                and (gia_data_xr.lon.max() > 180 and gia_data_xr.lon.min() >= 0)
            ):  # data indexed on -180 to 180 longitude grids and GIA correction on 0 to 360 ones
                gia_data_xr = grid360to180(gia_data_xr)

            if (
                gia_data_xr.lon.values.shape
                != grace_collection_grid_corr.data.lon.values.shape
                or gia_data_xr.lon.values.min()
                != grace_collection_grid_corr.data.lon.values.min()
            ) or (
                gia_data_xr.lat.values.shape
                != grace_collection_grid_corr.data.lat.values.shape
                or gia_data_xr.lat.values.min()
                != grace_collection_grid_corr.data.lat.values.min()
            ):
                gia_data_xr = gia_data_xr.interp(
                    lat=grace_collection_grid_corr.data.lat.values,
                    lon=grace_collection_grid_corr.data.lon.values,
                    method="cubic",
                    kwargs={"fill_value": None},
                )

            return gia_data_xr

        if is_multi_correction:
            gia_model_list = gia_model.split("+")
            gia_id = "Mean " + "+".join(
                [
                    "_".join(
                        os.path.basename(gia_corrections_dict[x])
                        .replace(".nc", "")
                        .split("_")[3:-1]
                    )
                    for x in gia_model_list
                ]
            )

            gia_corrections_list = [
                fix_coordinates(
                    read_gia_model(gia_corrections_dict[model]), grace_collection_grid
                )
                for model in gia_model_list
            ]
            gia_data_xr = xr.concat(gia_corrections_list, dim="model").mean(dim="model")
            gia_data_std = xr.concat(gia_corrections_list, dim="model").std(dim="model")

        else:
            gia_id = "_".join(
                os.path.basename(gia_corrections_dict[gia_model])
                .replace(".nc", "")
                .split("_")[3:-1]
            )

            gia_data_xr = read_gia_model(gia_corrections_dict[gia_model])
            gia_data_xr = fix_coordinates(gia_data_xr, grace_collection_grid)
            gia_data_std = None

        gia_data_spread_xr = spread_gia_signal_over_time(
            gia_data_xr, grace_collection_grid_corr.data.date.values
        )

        if gia_data_std is not None:
            sigma_gia_data_spread_xr = spread_gia_signal_over_time(
                gia_data_std, grace_collection_grid_corr.data.date.values
            )
        else:
            sigma_gia_data_spread_xr = (
                abs(gia_data_spread_xr - gia_data_spread_xr[0]) / 2
            )

        ewh_corrected = (
            grace_collection_grid_corr.data.ewh - gia_data_spread_xr
        ).rename("ewh")
        sigma_ewh_corrected = (
            (grace_collection_grid_corr.data.sigma_ewh**2 + sigma_gia_data_spread_xr**2)
            ** 0.5
        ).rename("sigma_ewh")

        grace_collection_grid_corr.data = xr.merge(
            (ewh_corrected, abs(sigma_ewh_corrected))
        )
        grace_collection_grid_corr.processing.append(f"Corrected for GIA ({gia_id})")
        return grace_collection_grid_corr


def read_gia_model(filename: str) -> xr.DataArray:
    """Read a GIA model grid from a NetCDF file.

    The ``GIA_mass_rate_300km_smooth`` variable is read, missing values are
    replaced by zero and the field is multiplied by 100.

    Parameters
    ----------
    filename : str
        Path to the NetCDF file holding the GIA model.

    Returns
    -------
    xarray.DataArray
        The GIA mass-rate grid.

    Notes
    -----
    The JPL Tellus GIA files give the mass rate in metres of water per year;
    it is multiplied by 100 to return cm/yr of equivalent water height, the
    unit used throughout gracetbox.
    """
    gia_grid = xr.open_dataset(filename).GIA_mass_rate_300km_smooth.fillna(0) * 100

    return gia_grid


def spread_gia_signal_over_time(
    gia_grid: xr.DataArray, dates: list[datetime.datetime]
) -> xr.DataArray:
    """Turn a GIA rate grid into a time-varying field centred on its mean.

    Each date is converted to a decimal year and used to scale ``gia_grid``,
    producing one grid per date. The temporal mean of the resulting stack is
    then subtracted so the output is zero-mean in time.

    Parameters
    ----------
    gia_grid : xarray.DataArray
        GIA grid expressed as a linear rate (per year).
    dates : list of datetime.datetime
        Epochs at which to evaluate the GIA contribution.

    Returns
    -------
    xarray.DataArray
        Array with dimensions ``("date", "lat", "lon")`` holding the
        time-demeaned GIA contribution at each requested date.
    """
    gia_grid_spread = []
    for date in dates:
        g_date = date_datetime2decimal_year(date)
        gia_grid_spread.append(g_date * gia_grid)

    gia_grid_spread = xr.DataArray(
        gia_grid_spread,
        dims=["date", "lat", "lon"],
        coords={"date": dates, "lat": gia_grid.lat, "lon": gia_grid.lon},
    )

    return gia_grid_spread - gia_grid_spread.mean(dim="date")
