"""Longitude convention and precision conversions for gridded datasets."""

import xarray as xr


def grid360to180(data_xr: xr.Dataset) -> xr.Dataset:
    """Convert a Dataset with longitudes in [0, 360] to [-180, 180].

    Works for any Dataset variables (e.g., ``ewh``, ``sigma_ewh``).

    Parameters
    ----------
    data_xr : xarray.Dataset
        Dataset with a ``lon`` coordinate.

    Returns
    -------
    xarray.Dataset
        The dataset with longitudes in [-180, 180]; returned unchanged if it
        already uses this convention.
    """
    if data_xr.lon.max() <= 180:
        return data_xr  # already converted

    # Split 0–180 and 180–360 parts
    ds_0_180 = data_xr.where(data_xr.lon <= 180, drop=True)  # keep [0,180]
    ds_180_360 = data_xr.where(data_xr.lon >= 180, drop=True)  # keep [180,360]

    # Shift longitudes >180 into [-180,0)
    ds_180_360 = ds_180_360.assign_coords(
        lon=ds_180_360.lon - 360
    )  # shift from [180,360] to [-180,0]

    # Recombine + sort
    ds_new = xr.concat([ds_180_360, ds_0_180], dim="lon")
    ds_new = ds_new.sel(
        lon=~ds_new.lon.to_index().duplicated()
    )  # Remove the possible former 360° duplicate which is now 0°
    ds_new = ds_new.sortby("lat", ascending=False).sortby("lon", ascending=True)

    return ds_new


def grid180to360(data_xr: xr.Dataset) -> xr.Dataset:
    """Convert a Dataset with longitudes in [-180, 180] to [0, 360].

    Works for any Dataset variables (e.g., ``ewh``, ``sigma_ewh``).

    Parameters
    ----------
    data_xr : xarray.Dataset
        Dataset with a ``lon`` coordinate.

    Returns
    -------
    xarray.Dataset
        The dataset with longitudes in [0, 360]; returned unchanged if it
        already uses this convention.
    """
    if data_xr.lon.max() > 180:
        return data_xr  # already converted

    # Split negative and positive longitudes
    ds_neg = data_xr.where(data_xr.lon <= 0, drop=True)  # keep [-180,0]
    ds_pos = data_xr.where(data_xr.lon >= 0, drop=True)  # keep [0,180]

    # Shift negatives into [180,360)
    ds_neg = ds_neg.assign_coords(
        lon=ds_neg.lon + 360
    )  # shift from [-180,0] to [180,360]

    # Recombine + sort
    ds_new = xr.concat([ds_pos, ds_neg], dim="lon")
    ds_new = ds_new.sel(
        lon=~ds_new.lon.to_index().duplicated()
    )  # Remove the possible former -180° duplicate which is now 180°
    ds_new = ds_new.sortby("lat", ascending=False).sortby("lon", ascending=True)

    return ds_new


def float64to32(data_xr: xr.Dataset) -> xr.Dataset:
    """Convert all float64 variables in a Dataset to float32 to save memory.

    The ``lat`` and ``lon`` coordinates are converted as well.

    Parameters
    ----------
    data_xr : xarray.Dataset
        Dataset to convert.

    Returns
    -------
    xarray.Dataset
        The dataset with float32 variables and coordinates.
    """
    # Convert data variables to float32
    for var in data_xr.data_vars:
        if data_xr[var].dtype == "float64":
            data_xr[var] = data_xr[var].astype("float32")

    # Convert coordinates to float32
    data_xr = data_xr.assign_coords(lat=data_xr.coords["lat"].astype("float32"))
    data_xr = data_xr.assign_coords(lon=data_xr.coords["lon"].astype("float32"))

    return data_xr
