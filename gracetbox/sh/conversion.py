"""Spherical-harmonic and grid conversions with uncertainty propagation.

Converts between geopotential (Stokes) coefficients, equivalent water height
(EWH) coefficients and EWH grids, in both directions.
"""

from typing import Literal, get_args

import numpy as np
import pandas as pda
import xarray as xr

from ..config import _Love_number_file
from ..grid import grid180to360
from ..utils import propagate_uncertainty_mc

GridUncertaintyMethod = Literal["analytic", "mc", "approx", "none"]


def validate_grid_uncertainty_method(method: str) -> GridUncertaintyMethod:
    """Normalise and validate a grid uncertainty-propagation method name.

    Parameters
    ----------
    method : str
        Method name; case and surrounding whitespace are ignored.

    Returns
    -------
    str
        The normalised method, one of ``"analytic"``, ``"mc"``, ``"approx"`` or
        ``"none"``.

    Raises
    ------
    ValueError
        If ``method`` is not one of the supported values.
    """
    normalized = method.strip().lower()
    if normalized not in get_args(GridUncertaintyMethod):
        raise ValueError(
            f"Unsupported grid uncertainty method: {method!r}. Expected one of {get_args(GridUncertaintyMethod)}"
        )
    return normalized  # type: ignore[return-value]


def geopotential_sh2ewh_sh(
    data: pda.DataFrame, love_number_file: str = _Love_number_file
) -> pda.DataFrame:
    """Convert geopotential (Stokes) coefficients to equivalent-water-height coefficients.

    Each coefficient is multiplied by the isotropic, degree-dependent factor
    ``RHOE * AE * (2 * l + 1) / (3 * RHOW * (1 + k_l)) * 1e2``, where ``k_l`` are
    the load Love numbers read from ``love_number_file`` and ``AE = 6371000`` m,
    ``RHOE = 5514`` kg/m^3, ``RHOW = 1000`` kg/m^3. The ``sigma_C`` and
    ``sigma_S`` columns are multiplied by the absolute value of the same factor.

    Parameters
    ----------
    data : pandas.DataFrame
        Coefficient table indexed by ``degree`` (and possibly ``order`` and
        ``date``) with columns ``C``, ``S``, ``sigma_C`` and ``sigma_S``.
    love_number_file : str, optional
        Path to the text file of load Love numbers (columns 2-4 read as
        ``h``, ``l``, ``k``). Defaults to the packaged file.

    Returns
    -------
    pandas.DataFrame
        Coefficient table with the same structure as ``data``, scaled to
        equivalent water height.

    Notes
    -----
    Each coefficient is multiplied by
    ``RHOE * AE * (2 l + 1) / (3 * RHOW * (1 + k_l))``, which gives metres of
    equivalent water height, and by ``1e2`` to return centimetres, the unit
    used throughout gracetbox.
    """
    degrees = data.index.get_level_values("degree").unique().tolist()
    AE = 6371000.0  # [m]
    RHOE = 5514.0  # [kg/m^3]
    RHOW = 1000.0  # [kg/m^3]
    (hlove, llove, klove) = np.loadtxt(
        love_number_file, usecols=range(1, 4), unpack=True
    )

    coef_klove_list = [
        [
            degree,
            order,
            RHOE * AE * (2 * degree + 1) / (3 * RHOW * (1 + klove[degree])) * 10**2,
            RHOE * AE * (2 * degree + 1) / (3 * RHOW * (1 + klove[degree])) * 10**2,
        ]
        for degree in degrees
        for order in range(0, degree + 1)
    ]
    klove_coef_pda = (
        pda.DataFrame(coef_klove_list, columns=["degree", "order", "C", "S"])
        .set_index(["degree", "order"])
        .sort_index()
    )
    klove_coef_pda["sigma_C"] = abs(klove_coef_pda["C"])
    klove_coef_pda["sigma_S"] = abs(klove_coef_pda["S"])
    return data * klove_coef_pda


def ewh_sh2ewh_grid(
    data: pda.DataFrame,
    interval: float = 1,
    lat_max: float | None = None,
    lat_min: float | None = None,
    lon_max: float | None = None,
    lon_min: float | None = None,
    n_mc: int | None = None,
    method: GridUncertaintyMethod = "analytic",
) -> xr.Dataset:
    """Convert spherical harmonic coefficients to EWH grids and uncertainties.

    Parameters
    ----------
    data : pandas.DataFrame
        Spherical harmonic coefficients ``C`` and ``S`` and their associated
        uncertainties ``sigma_C`` and ``sigma_S``.
    interval : float, default=1
        Spatial resolution of the output grid in degrees.
    lat_max : float or None, default=None
        Maximum latitude of the output grid in degrees. If ``None``, the
        maximum latitude is determined automatically.
    lat_min : float or None, default=None
        Minimum latitude of the output grid in degrees. If ``None``, the
        minimum latitude is determined automatically.
    lon_max : float or None, default=None
        Maximum longitude of the output grid in degrees. If ``None``, the
        maximum longitude is determined automatically.
    lon_min : float or None, default=None
        Minimum longitude of the output grid in degrees. If ``None``, the
        minimum longitude is determined automatically.
    n_mc : int or None, default=None
        Number of Monte Carlo realizations used when ``method="mc"``.
        If ``None``, the number of realizations is determined adaptively.
    method : {"analytic", "mc", "approx", "none"}, default="analytic"
        Method used to propagate coefficient uncertainties.

        * ``"analytic"`` : Exact variance propagation assuming independent
          coefficient uncertainties.
        * ``"mc"`` : Adaptive Monte Carlo uncertainty propagation, available
          for the pyshtools fallback.
        * ``"approx"`` : First-order linear approximation. The uncertainties
          ``sigma_C`` and ``sigma_S`` are directly synthesized as if they
          were signed coefficients. This method is fast and requires no
          random draws, but is less accurate.
        * ``"none"`` : Disable uncertainty propagation. ``sigma_ewh`` is
          set to zero.

    Returns
    -------
    xarray.Dataset
        Dataset containing the equivalent water height (``ewh``) and its
        associated uncertainty (``sigma_ewh``).

    """
    method = validate_grid_uncertainty_method(method)

    if lat_max is None:
        lat_max = 90 - interval / 2
    if lat_min is None:
        lat_min = -90 + interval / 2
    if lon_max is None:
        lon_max = 180 - interval / 2
    if lon_min is None:
        lon_min = -180 + interval / 2

    try:
        import lenapy.utils.harmo as lp_harmo  # TEMP : lenapy is developped by CNES

        latitudes = np.arange(lat_max, lat_min - interval, -interval)
        longitudes = np.arange(lon_min, lon_max + interval, interval)

        coeffs_xr = (
            data[["C", "S"]]
            .to_xarray()
            .fillna(0)
            .rename({"degree": "l", "order": "m", "C": "clm", "S": "slm"})
        )
        sigma_xr = (
            data[["sigma_C", "sigma_S"]]
            .to_xarray()
            .fillna(0)
            .rename({"degree": "l", "order": "m", "sigma_C": "clm", "sigma_S": "slm"})
        )

        # Deterministic synthesis for the data
        data_xr = lp_harmo.sh_to_grid(
            coeffs_xr, unit="norm", latitude=latitudes, longitude=longitudes
        )
        data_xr = data_xr.rename({"latitude": "lat", "longitude": "lon"}).rename("ewh")
        data_xr = data_xr.sortby("lon", ascending=True).sortby("lat", ascending=False)

        if method == "analytic":
            sigma_xr_out = (
                lp_harmo.sh_to_grid(
                    sigma_xr,
                    unit="norm",
                    latitude=latitudes,
                    longitude=longitudes,
                    errors=True,
                )
                .rename({"latitude": "lat", "longitude": "lon"})
                .rename("sigma_ewh")
            )
        elif method == "mc":
            mean = np.stack([coeffs_xr.clm.values, coeffs_xr.slm.values], axis=0)
            sigma = np.stack([sigma_xr.clm.values, sigma_xr.slm.values], axis=0)
            sample_for_lp = xr.Dataset(
                {
                    "clm": (("l", "m"), np.empty_like(mean[0])),
                    "slm": (("l", "m"), np.empty_like(mean[1])),
                }
            )

            def transform(sample: np.ndarray) -> np.ndarray:
                sample_for_lp["clm"].data = sample[0]
                sample_for_lp["slm"].data = sample[1]
                return lp_harmo.sh_to_grid(
                    sample_for_lp, unit="norm", latitude=latitudes, longitude=longitudes
                ).values

            sigma_grid = propagate_uncertainty_mc(mean, sigma, n_mc, transform)
            sigma_xr_out = xr.DataArray(
                sigma_grid,
                dims=["lat", "lon"],
                coords={"lat": latitudes, "lon": longitudes},
            ).rename("sigma_ewh")
        elif method == "none":
            sigma_xr_out = xr.DataArray(
                np.zeros((len(latitudes), len(longitudes))),
                dims=["lat", "lon"],
                coords={"lat": latitudes, "lon": longitudes},
            ).rename("sigma_ewh")
        else:
            # method == 'approx': direct synthesis of sigma values (first-order approximation)
            sigma_xr_approx = lp_harmo.sh_to_grid(
                sigma_xr, unit="norm", latitude=latitudes, longitude=longitudes
            )
            sigma_xr_out = sigma_xr_approx.rename(
                {"latitude": "lat", "longitude": "lon"}
            ).rename("sigma_ewh")

        sigma_xr_out = sigma_xr_out.sortby("lon", ascending=True).sortby(
            "lat", ascending=False
        )

    except ImportError:
        print(
            "lenapy is not installed. Please install it first. Uses pyshtools instead."
        )
        import pyshtools as pysh

        coeffs = data.query("degree<90").reset_index()
        l_vals = coeffs["degree"].to_numpy(dtype=int)
        m_vals = coeffs["order"].to_numpy(dtype=int)
        max_degree = int(coeffs["degree"].max())

        xlm = np.zeros((2, max_degree + 1, max_degree + 1))
        sigma_xlm = np.zeros((2, max_degree + 1, max_degree + 1))

        xlm[0, l_vals, m_vals] = coeffs["C"].to_numpy(dtype=float)
        xlm[1, l_vals, m_vals] = coeffs["S"].to_numpy(dtype=float)

        sigma_coeffs = data.query("degree<90").reset_index()[
            ["degree", "order", "sigma_C", "sigma_S"]
        ]
        sigma_l_vals = sigma_coeffs["degree"].to_numpy(dtype=int)
        sigma_m_vals = sigma_coeffs["order"].to_numpy(dtype=int)
        sigma_xlm[0, sigma_l_vals, sigma_m_vals] = sigma_coeffs["sigma_C"].to_numpy(
            dtype=float
        )
        sigma_xlm[1, sigma_l_vals, sigma_m_vals] = sigma_coeffs["sigma_S"].to_numpy(
            dtype=float
        )

        # Deterministic synthesis of the data
        data_grid = pysh.expand.MakeGrid2D(
            xlm,
            interval=interval,
            north=lat_max,
            south=lat_min,
            west=lon_min,
            east=lon_max,
        )
        data_xr = xr.DataArray(
            data_grid,
            dims=["lat", "lon"],
            coords={
                "lat": np.arange(lat_max, lat_min - interval, -interval),
                "lon": np.arange(lon_min, lon_max + interval, interval),
            },
        ).rename("ewh")

        if method == "analytic":
            raise ImportError(
                "Analytical SH-to-grid uncertainty propagation requires lenapy"
            ) from None
        elif method == "mc":

            def transform(sample: np.ndarray) -> np.ndarray:
                return pysh.expand.MakeGrid2D(
                    sample,
                    interval=interval,
                    north=lat_max,
                    south=lat_min,
                    west=lon_min,
                    east=lon_max,
                )

            sigma_grid = propagate_uncertainty_mc(xlm, sigma_xlm, n_mc, transform)
            sigma_xr_out = xr.DataArray(
                sigma_grid,
                dims=["lat", "lon"],
                coords={
                    "lat": np.arange(lat_max, lat_min - interval, -interval),
                    "lon": np.arange(lon_min, lon_max + interval, interval),
                },
            ).rename("sigma_ewh")
        elif method == "none":
            sigma_xr_out = xr.DataArray(
                np.zeros_like(data_grid),
                dims=["lat", "lon"],
                coords={
                    "lat": np.arange(lat_max, lat_min - interval, -interval),
                    "lon": np.arange(lon_min, lon_max + interval, interval),
                },
            ).rename("sigma_ewh")
        else:
            # method == 'approx': synthesize from sigma as if they were signed coefficients (first-order approximation)
            sigma_grid_approx = abs(
                pysh.expand.MakeGrid2D(
                    sigma_xlm,
                    interval=interval,
                    north=lat_max,
                    south=lat_min,
                    west=lon_min,
                    east=lon_max,
                )
            )
            sigma_xr_out = xr.DataArray(
                sigma_grid_approx,
                dims=["lat", "lon"],
                coords={
                    "lat": np.arange(lat_max, lat_min - interval, -interval),
                    "lon": np.arange(lon_min, lon_max + interval, interval),
                },
            ).rename("sigma_ewh")

        sigma_xr_out = sigma_xr_out.sortby("lon", ascending=True).sortby(
            "lat", ascending=False
        )

    # Merge and return
    data_xr = xr.merge([data_xr, sigma_xr_out])

    return data_xr


def geopotential_sh2ewh_grid(
    data: pda.DataFrame,
    love_number_file: str = _Love_number_file,
    n_mc: int | None = None,
    method: GridUncertaintyMethod = "analytic",
) -> xr.DataArray:
    """Convert geopotential (Stokes) coefficients directly to an EWH grid.

    Convenience wrapper chaining :func:`geopotential_sh2ewh_sh` and
    :func:`ewh_sh2ewh_grid`.

    Parameters
    ----------
    data : pandas.DataFrame
        Geopotential coefficient table with columns ``C``, ``S``, ``sigma_C``
        and ``sigma_S``.
    love_number_file : str, optional
        Path to the load Love numbers file. Defaults to the packaged file.
    n_mc : int or None, optional
        Number of Monte Carlo realisations used when ``method="mc"``. When
        ``None`` the count is chosen adaptively. Default is ``None``.
    method : {"analytic", "mc", "approx", "none"}, optional
        Uncertainty-propagation method (see :func:`ewh_sh2ewh_grid`). Default is
        ``"analytic"``.

    Returns
    -------
    xarray.Dataset
        Dataset with the equivalent water height (``ewh``) and its uncertainty
        (``sigma_ewh``).
    """
    return ewh_sh2ewh_grid(
        geopotential_sh2ewh_sh(data, love_number_file=love_number_file),
        n_mc=n_mc,
        method=method,
    )


def ewh_grid2ewh_sh(data: xr.Dataset | xr.DataArray) -> pda.DataFrame:
    """Convert an equivalent-water-height grid to spherical-harmonic coefficients.

    The grid is analysed up to a maximum degree inferred from its longitude
    spacing. The ``lenapy`` backend is used when available, otherwise
    ``pyshtools``. When an uncertainty field is present it is projected to
    spherical harmonics as a first-order approximation (its absolute values are
    analysed); otherwise the ``sigma_C`` / ``sigma_S`` columns are set to zero.

    Parameters
    ----------
    data : xarray.Dataset or xarray.DataArray
        Either a ``Dataset`` with an ``ewh`` variable (and an optional
        ``sigma_ewh``), or a bare ``DataArray`` holding the EWH grid.

    Returns
    -------
    pandas.DataFrame
        Coefficient table indexed by ``("degree", "order")`` (with
        ``degree >= order``) and columns ``C``, ``S``, ``sigma_C`` and
        ``sigma_S``.
    """
    # Accept both Dataset (ewh + optional sigma_ewh) and plain DataArray (ewh only).
    if isinstance(data, xr.Dataset):
        ewh_da = data["ewh"]
        sigma_da = data.get("sigma_ewh", None)
    else:
        ewh_da = data.rename("ewh")
        sigma_da = None

    data_df = ewh_da.to_dataframe(name="ewh").sort_index().reset_index()
    lon = data_df.lon.values
    interval = (max(lon) - min(lon)) / (len(list(set(lon))) - 1)
    lmax = int(90 / interval) - 1

    try:
        import lenapy.utils.harmo as lp_harmo  # TEMP : lenapy is developped by CNES. The needed version >= 0.9 will shortly be available on github : https://github.com/CNES/lenapy

        sh_main = ewh_da.rename({"lat": "latitude", "lon": "longitude"})
        sh_main = (
            lp_harmo.grid_to_sh(sh_main, lmax=lmax, unit="norm")
            .to_dataframe()
            .reset_index()
        )
        sh_main = sh_main.rename(
            {"l": "degree", "m": "order", "clm": "C", "slm": "S"}, axis=1
        )

        if sigma_da is not None:
            # First-order approximation: project sigma field to SH and keep absolute values.
            sh_sigma = abs(sigma_da).rename({"lat": "latitude", "lon": "longitude"})
            sh_sigma = (
                lp_harmo.grid_to_sh(sh_sigma, lmax=lmax, unit="norm")
                .to_dataframe()
                .reset_index()
            )
            sh_sigma = sh_sigma.rename(
                {"l": "degree", "m": "order", "clm": "sigma_C", "slm": "sigma_S"},
                axis=1,
            )
            sh_sigma[["sigma_C", "sigma_S"]] = sh_sigma[["sigma_C", "sigma_S"]].abs()
            sh_pda = pda.merge(
                sh_main,
                sh_sigma[["degree", "order", "sigma_C", "sigma_S"]],
                on=["degree", "order"],
                how="left",
            )
        else:
            sh_pda = sh_main
            sh_pda["sigma_C"] = 0.0
            sh_pda["sigma_S"] = 0.0

    except ImportError:
        print(
            "lenapy is not installed. Please install it first. Uses pyshtools instead."
        )
        import pyshtools as pysh

        # pyshtools expects longitudes in [0, 360]
        if float(ewh_da.lon.min()) < 0:
            ds_conv = xr.Dataset({"ewh": ewh_da})
            if sigma_da is not None:
                ds_conv["sigma_ewh"] = sigma_da
            ds_conv = grid180to360(ds_conv)
            ewh_da = ds_conv["ewh"]
            sigma_da = ds_conv.get("sigma_ewh", None)

        data_coeffs = pysh.SHGrid.from_xarray(ewh_da).expand().coeffs
        c_pda = xr.DataArray(
            data_coeffs[0, :, :],
            dims=["degree", "order"],
            coords={
                "degree": range(data_coeffs[0, :, :].shape[0]),
                "order": range(data_coeffs[0, :, :].shape[1]),
            },
        ).to_dataframe(name="C")
        s_pda = xr.DataArray(
            data_coeffs[1, :, :],
            dims=["degree", "order"],
            coords={
                "degree": range(data_coeffs[1, :, :].shape[0]),
                "order": range(data_coeffs[1, :, :].shape[1]),
            },
        ).to_dataframe(name="S")

        if sigma_da is not None:
            sigma_coeffs = pysh.SHGrid.from_xarray(abs(sigma_da)).expand().coeffs
            sigma_c_pda = xr.DataArray(
                abs(sigma_coeffs[0, :, :]),
                dims=["degree", "order"],
                coords={
                    "degree": range(sigma_coeffs[0, :, :].shape[0]),
                    "order": range(sigma_coeffs[0, :, :].shape[1]),
                },
            ).to_dataframe(name="sigma_C")
            sigma_s_pda = xr.DataArray(
                abs(sigma_coeffs[1, :, :]),
                dims=["degree", "order"],
                coords={
                    "degree": range(sigma_coeffs[1, :, :].shape[0]),
                    "order": range(sigma_coeffs[1, :, :].shape[1]),
                },
            ).to_dataframe(name="sigma_S")
            sh_pda = pda.concat(
                [c_pda, s_pda, sigma_c_pda, sigma_s_pda], axis=1
            ).reset_index()
        else:
            sh_pda = pda.concat([c_pda, s_pda], axis=1).reset_index()
            sh_pda["sigma_C"] = 0.0
            sh_pda["sigma_S"] = 0.0

    sh_pda = (
        sh_pda.loc[sh_pda.degree >= sh_pda.order]
        .set_index(["degree", "order"])
        .sort_index()
    )

    return sh_pda


def ewh_sh2geopotential_sh(
    data: pda.DataFrame, love_number_file: str = _Love_number_file
) -> pda.DataFrame:
    """Convert equivalent-water-height coefficients back to geopotential coefficients.

    Inverse of :func:`geopotential_sh2ewh_sh`: each coefficient is divided by
    the isotropic, degree-dependent factor
    ``RHOE * AE * (2 * l + 1) / (3 * RHOW * (1 + k_l)) * 1e2``, with ``k_l`` the
    load Love numbers from ``love_number_file`` and ``AE = 6371000`` m,
    ``RHOE = 5514`` kg/m^3, ``RHOW = 1000`` kg/m^3.

    Parameters
    ----------
    data : pandas.DataFrame
        Equivalent-water-height coefficient table with columns ``C``, ``S``,
        ``sigma_C`` and ``sigma_S``.
    love_number_file : str, optional
        Path to the load Love numbers file. Defaults to the packaged file.

    Returns
    -------
    pandas.DataFrame
        Geopotential (Stokes) coefficient table with the same structure as
        ``data``.

    Notes
    -----
    The ``1e2`` factor of the scaling converts the input from centimetres of
    equivalent water height back to metres before the conversion to
    geopotential coefficients.
    """
    degrees = data.index.get_level_values("degree").unique().tolist()
    AE = 6371000.0  # [m]
    RHOE = 5514.0  # [kg/m^3]
    RHOW = 1000.0  # [kg/m^3]
    (hlove, llove, klove) = np.loadtxt(
        love_number_file, usecols=range(1, 4), unpack=True
    )

    coef_klove_list = [
        [
            degree,
            order,
            RHOE * AE * (2 * degree + 1) / (3 * RHOW * (1 + klove[degree])) * 10**2,
            RHOE * AE * (2 * degree + 1) / (3 * RHOW * (1 + klove[degree])) * 10**2,
        ]
        for degree in degrees
        for order in range(0, degree + 1)
    ]
    klove_coef_pda = (
        pda.DataFrame(coef_klove_list, columns=["degree", "order", "C", "S"])
        .set_index(["degree", "order"])
        .sort_index()
    )
    klove_coef_pda["sigma_C"] = abs(klove_coef_pda["C"])
    klove_coef_pda["sigma_S"] = abs(klove_coef_pda["S"])
    return data / klove_coef_pda


def ewh_grid2geopotential_sh(
    data: xr.DataArray, love_number_file: str = _Love_number_file
) -> pda.DataFrame:
    """Convert an equivalent-water-height grid directly to geopotential coefficients.

    Convenience wrapper chaining :func:`ewh_grid2ewh_sh` and
    :func:`ewh_sh2geopotential_sh`.

    Parameters
    ----------
    data : xarray.Dataset or xarray.DataArray
        EWH grid, as accepted by :func:`ewh_grid2ewh_sh`.
    love_number_file : str, optional
        Path to the load Love numbers file. Defaults to the packaged file.

    Returns
    -------
    pandas.DataFrame
        Geopotential (Stokes) coefficient table with columns ``C``, ``S``,
        ``sigma_C`` and ``sigma_S``.
    """
    return ewh_sh2geopotential_sh(
        ewh_grid2ewh_sh(data), love_number_file=love_number_file
    )
