"""Time series of GRACE / GRACE-FO gridded fields."""

from __future__ import annotations

import datetime
from collections.abc import Callable
from copy import deepcopy
from typing import TYPE_CHECKING

import matplotlib as mpl
import numpy as np
import pandas as pda
import xarray as xr
from tqdm.auto import tqdm
from typing_extensions import Self

from . import GRACECollection
from .analysis import model_poly1_n_2sins
from .correction.error_scaling import scale_formal_error
from .grid import float64to32, grid360to180
from .plot import plot_grid_time_series, plot_map
from .sh import ewh_grid2ewh_sh
from .utils import (
    available_cpus,
    date_datetime2decimal_year,
    large_cmap,
    multiprocessing_context,
)

if TYPE_CHECKING:
    from . import GRACECollectionSH

_G_EWH = None
_G_SIGMA_EWH = None
_G_LAT = None
_G_LON = None
_G_DATE = None
_G_DECIMAL_YEARS = None
_G_MODEL_METHOD = None
_G_RETURN_TS = None


def _init_model_worker(
    ewh,
    sigma_ewh,
    lat_vals,
    lon_vals,
    date_vals,
    decimal_years,
    model_method,
    return_ts,
):
    global \
        _G_EWH, \
        _G_SIGMA_EWH, \
        _G_LAT, \
        _G_LON, \
        _G_DATE, \
        _G_DECIMAL_YEARS, \
        _G_MODEL_METHOD, \
        _G_RETURN_TS
    _G_EWH = ewh
    _G_SIGMA_EWH = sigma_ewh
    _G_LAT = lat_vals
    _G_LON = lon_vals
    _G_DATE = date_vals
    _G_DECIMAL_YEARS = decimal_years
    _G_MODEL_METHOD = model_method
    _G_RETURN_TS = return_ts


def _pool_model_worker(task):
    ilat, ilon = task
    lat = float(_G_LAT[ilat])
    lon = float(_G_LON[ilon])

    y = np.ascontiguousarray(_G_EWH[:, ilat, ilon])
    sigma_y = (
        np.ascontiguousarray(_G_SIGMA_EWH[:, ilat, ilon])
        if _G_SIGMA_EWH is not None
        else None
    )
    model, lambda_model = _G_MODEL_METHOD(y, _G_DECIMAL_YEARS, s_values=sigma_y)

    if _G_RETURN_TS:
        return pda.DataFrame(
            {
                "model": lambda_model(_G_DECIMAL_YEARS),
                "date": _G_DATE,
                "lat": lat,
                "lon": lon,
            }
        )

    model["lat"] = lat
    model["lon"] = lon
    return model


class GRACECollectionGrid(GRACECollection):
    """A GRACE / GRACE-FO collection stored as gridded fields.

    The ``data`` payload is an :class:`xarray.Dataset` with an ``ewh``
    (equivalent water height) variable and its ``sigma_ewh`` uncertainty, on
    ``lat`` / ``lon`` axes and, for time series, a ``date`` axis. In addition to
    the base metadata this class tracks the grid ``resolution`` (degrees) and
    ``bbox`` (``[lon_min, lon_max, lat_min, lat_max]``).

    It adds gridded operations: model fitting per grid point, temporal mean
    removal, formal-error scaling, conversion to spherical harmonics, float32
    downcasting and XYZ/xarray import-export.
    """

    data: xr.Dataset

    def __init__(self) -> None:
        self.resolution: float = 0.0
        self.bbox: list[float] = []
        super().__init__()

    def __str__(self) -> str:
        """Return the base summary completed with the resolution and bounding box."""
        desc_string_list = super().__str__().split("\n")

        i = 0
        while (
            i < len(desc_string_list) and "Processing steps" not in desc_string_list[i]
        ):
            i += 1
        if "Processing steps" in desc_string_list[i]:
            i -= 1

        # If "Unit" is not present, append at the end to keep __str__ robust.
        insert_at = i + 1 if i < len(desc_string_list) else len(desc_string_list)
        desc_string_list.insert(
            insert_at, "{:>25} : {}°".format("Resolution", self.resolution)
        )
        desc_string_list.insert(
            insert_at + 1,
            "{:>25} : {}".format("BBox", ", ".join(list(map(str, self.bbox)))),
        )
        desc_string = "\n".join(desc_string_list)

        return desc_string

    def __getitem__(self, key) -> Self:
        """Return a copy restricted to a selection of the data.

        Parameters
        ----------
        key : slice, datetime.date or dict
            A date or a slice of dates, or a mapping passed to
            :meth:`xarray.Dataset.sel` (e.g. ``{"lat": slice(-10, 10)}``).

        Returns
        -------
        GRACECollectionGrid
            The selected collection.

        Raises
        ------
        TypeError
            If ``key`` has another type.
        """
        self_slice = self.copy()

        if isinstance(key, (slice, datetime.date)):
            self_slice.data = self.data.sel(date=key)
        elif isinstance(key, dict):
            self_slice.data = self.data.sel(**key)
        else:
            raise TypeError(f"Unsupported key type {type(key)} for slicing")

        self_slice.update()
        return self_slice

    def update(self) -> None:
        """Normalise the gridded payload and refresh derived metadata.

        Promotes a bare :class:`xarray.DataArray` to an ``ewh`` / ``sigma_ewh``
        dataset, wraps longitudes to ``[-180, 180]``, optionally downcasts to
        float32, sorts the axes, refreshes ``date``, and recomputes
        ``resolution`` and ``bbox`` before delegating to
        :meth:`GRACECollection.update`.
        """
        if isinstance(self.data, xr.DataArray):
            self.data = xr.merge(
                [self.data.rename("ewh"), abs(self.data.rename("sigma_ewh")) * 0]
            )

        self.data = grid360to180(self.data)

        if "Converted data to float32" in self.processing:
            self.data = float64to32(self.data)

        self.date = self.data.date.values.tolist()
        if not isinstance(self.date, list):
            self.date = [self.date]
            self.data = self.data.drop_vars("date", errors="ignore")
            self.data = self.data.sortby("lat", ascending=False).sortby(
                "lon", ascending=True
            )
        else:
            self.data = self.data.sortby(["date", "lon"], ascending=True).sortby(
                "lat", ascending=False
            )
        self.date = list(sorted(list(set(self.date))))

        if "date" in self.data.dims:
            expected_dims = ("date", "lat", "lon")
        else:
            expected_dims = ("lat", "lon")
        if any(
            tuple(self.data[var].dims) != expected_dims for var in ["ewh", "sigma_ewh"]
        ):
            self.data = self.data.transpose(*expected_dims)

        self.resolution = float(
            (self.data.lat.max() - self.data.lat.min()) / (self.data.lat.shape[0] - 1)
        )
        self.bbox = [
            float(self.data.lon.min()),
            float(self.data.lon.max()),
            float(self.data.lat.min()),
            float(self.data.lat.max()),
        ]
        super().update()

    def plot_map(
        self,
        mtype: str = "trend",
        show: bool = False,
        filename: str | None = None,
        region: list[int] | None = None,
        cmap: mpl.colormaps | str = large_cmap,
        vmin: int | None = None,
        vmax: int | None = None,
        engine: str = "cartopy",
    ) -> None:
        """Plot a map of this collection or of one of its fitted model fields.

        Thin wrapper around :func:`gracetbox.plot.plot_map`.

        Parameters
        ----------
        mtype : str, optional
            Field to map: ``"trend"`` (default), ``"annual_amplitude"``,
            ``"half_annual_amplitude"`` or a ``"YYYY-MM-DD"`` date string.
        show : bool, optional
            If ``True``, display the figure. Default is ``False``.
        filename : str or None, optional
            If given, save the figure to this path. Default is ``None``.
        region : list of int or None, optional
            Bounding box ``[lon_min, lon_max, lat_min, lat_max]`` in degrees.
            Defaults to the whole globe.
        cmap : matplotlib.colors.Colormap or str, optional
            Colormap. Defaults to the package's ``large_cmap``.
        vmin, vmax : int or None, optional
            Colour-scale bounds. When ``None`` they default per ``mtype``.
        engine : str, optional
            Plotting backend: ``"cartopy"`` (default) or ``"pygmt"``.

        Returns
        -------
        None
        """
        if region is None:
            region = [-180, 180, -90, 90]
        plot_map(
            self,
            mtype=mtype,
            show=show,
            filename=filename,
            region=region,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            engine=engine,
        )

    def plot_ts(
        self,
        *grace_collection_grid_list: GRACECollectionGrid,
        lon: int,
        lat: int,
        show: bool = False,
        filename: str | None = None,
    ) -> None:
        """Plot the time series of this collection (and others) at one location.

        Thin wrapper around
        :func:`gracetbox.plot.plot_grid_time_series`.

        Parameters
        ----------
        *grace_collection_grid_list : GRACECollectionGrid
            Additional collections to overlay.
        lon : int
            Longitude of the point to extract, in degrees.
        lat : int
            Latitude of the point to extract, in degrees.
        show : bool, optional
            If ``True``, display the figure. Default is ``False``.
        filename : str or None, optional
            If given, save the figure to this path. Default is ``None``.

        Returns
        -------
        None
        """
        plot_grid_time_series(
            self,
            *grace_collection_grid_list,
            lon=lon,
            lat=lat,
            show=show,
            filename=filename,
        )

    def model(
        self,
        model_method: Callable = model_poly1_n_2sins,
        return_ts: bool = False,
        use_uncertainties: bool = True,
    ) -> xr.Dataset:
        """Fit a temporal model independently at every grid point.

        ``model_method`` is applied in parallel to each ``ewh`` time series
        (dates converted to decimal years), optionally weighted by
        ``sigma_ewh``.

        Parameters
        ----------
        model_method : callable, optional
            One of the fitting functions of
            :mod:`gracetbox.analysis.modeling`. It is called as
            ``model_method(values, decimal_years, s_values=...)``. Defaults to
            :func:`~gracetbox.analysis.model_poly1_n_2sins`.
        return_ts : bool, optional
            If ``True``, return the modelled time series at every grid point;
            otherwise return the estimated parameters per grid point. Default is
            ``False``.
        use_uncertainties : bool, optional
            If ``True``, pass ``sigma_ewh`` as the least-squares weights.
            Default is ``True``.

        Returns
        -------
        xarray.Dataset
            When ``return_ts`` is ``False``, a dataset over ``("lat", "lon")``
            with one variable per estimated parameter. When ``return_ts`` is
            ``True``, a dataset over ``("date", "lat", "lon")`` holding the
            ``model`` field.
        """
        ewh = np.ascontiguousarray(
            self.data.ewh.values
        )  # dims attendues: (date, lat, lon)
        sigma_ewh = (
            np.ascontiguousarray(self.data.sigma_ewh.values)
            if use_uncertainties
            else None
        )
        lat_vals = self.data.lat.values
        lon_vals = self.data.lon.values
        date_vals = self.data.date.values
        decimal_years = np.array(
            [date_datetime2decimal_year(d) for d in date_vals], dtype=np.float64
        )

        queue = [
            (ilat, ilon)
            for ilat in range(len(lat_vals))
            for ilon in range(len(lon_vals))
        ]

        n_workers = available_cpus()
        chunksize = max(1, len(queue) // (n_workers * 16))

        with multiprocessing_context().Pool(
            processes=n_workers,
            initializer=_init_model_worker,
            initargs=(
                ewh,
                sigma_ewh,
                lat_vals,
                lon_vals,
                date_vals,
                decimal_years,
                model_method,
                return_ts,
            ),
        ) as p:
            results = list(
                tqdm(
                    p.imap_unordered(_pool_model_worker, queue, chunksize=chunksize),
                    desc="Computing model for each point",
                    total=len(queue),
                    smoothing=0,
                )
            )

        if return_ts:
            return (
                pda.concat(results)
                .set_index(["date", "lat", "lon"])
                .sort_index()
                .to_xarray()
                .sortby("date", ascending=True)
                .sortby("lat", ascending=False)
                .sortby("lon", ascending=True)
            )
        else:
            return (
                pda.DataFrame(results)
                .set_index(["lat", "lon"])
                .sort_index()
                .to_xarray()
                .sortby("lat", ascending=False)
                .sortby("lon", ascending=True)
            )

    def remove_mean(self) -> None:
        """Subtract the temporal mean of ``ewh`` at every grid point, in place.

        A processing step is appended and :meth:`update` is called.

        Returns
        -------
        None
        """
        self.data["ewh"] -= self.data["ewh"].mean(dim="date")
        self.processing.append("Remove temporal mean")
        self.update()

    def scale_formal_error(self) -> None:
        """Rescale ``sigma_ewh`` from the residual ocean signal, in place.

        Delegates to
        :func:`gracetbox.correction.error_scaling.scale_formal_error` and
        copies back its ``data`` and ``processing``.

        Returns
        -------
        None
        """
        self_scaled = scale_formal_error(self)
        self.data = self_scaled.data
        self.processing = self_scaled.processing

        self.update()

    def to_xyz(self, filename: str, header: str = "") -> None:
        """Write the grid data as CSV and prepend the metadata header.

        The dataset is flattened to a table with columns ordered
        ``date, lon, lat, ewh, sigma_ewh`` (the ``date`` column is dropped when
        the collection holds a single date), written to ``filename``, then the
        base :meth:`GRACECollection.to_xyz` prepends the ``#`` metadata lines.

        Parameters
        ----------
        filename : str
            Destination path.
        header : str, optional
            Extra free-text header line. Default is ``""``.

        Returns
        -------
        None
        """
        self.update()

        ordered_cols = ["date", "lon", "lat", "ewh", "sigma_ewh"]
        df = self.data.to_dataframe().reset_index()

        drop_date = False
        if "date" in df.columns and df["date"].nunique() == 1:
            drop_date = True

        index_cols = ["lon", "lat"]
        if not drop_date:
            index_cols = ["date"] + index_cols

        df = df.set_index(index_cols).sort_index()

        given_cols = [c for c in ordered_cols if c in df.columns]
        extra_cols = [c for c in df.columns if c not in given_cols]
        final_cols = given_cols + extra_cols

        if drop_date and "date" in final_cols:
            final_cols.remove("date")

        df[final_cols].to_csv(filename, sep=",", header=True, index=True)

        super().to_xyz(filename, header)

    def to_sh(self, inplace: bool = False) -> GRACECollectionSH:
        """Convert the gridded EWH collection to spherical-harmonic coefficients.

        Each date's grid is analysed in parallel via
        :func:`gracetbox.sh.ewh_grid2ewh_sh`, and the metadata is carried
        over to a new :class:`~gracetbox.GRACECollectionSH`.

        Parameters
        ----------
        inplace : bool, optional
            If ``True``, also mutate this instance into a
            :class:`~gracetbox.GRACECollectionSH` (class, data, format, unit
            and processing are replaced). Default is ``False``.

        Returns
        -------
        GRACECollectionSH
            The spherical-harmonic collection.
        """
        from . import GRACECollectionSH

        self_grid = self.copy()

        queue = [
            self_grid.data.sel(date=date)
            for date in list(sorted(set(self_grid.data.date.values)))
        ]
        with multiprocessing_context().Pool(available_cpus()) as pool:
            sh_list = list(
                tqdm(
                    pool.imap(ewh_grid2ewh_sh, queue, chunksize=5),
                    desc=f"Converting {', '.join(self_grid.releases):} to EWH SH...",
                    total=len(queue),
                    smoothing=0,
                )
            )

        self_sh = GRACECollectionSH()

        self_sh.name = self_grid.name
        self_sh.missions = self_grid.missions
        self_sh.type = self_grid.type
        self_sh.centers = self_grid.centers
        self_sh.releases = self_grid.releases
        self_sh.processing = self_grid.processing
        self_sh.missing_date = self_grid.missing_date
        self_sh.interpolated_date = self_grid.interpolated_date

        self_sh.format = "SH"
        self_sh.processing += ["Converted to SH"]
        self_sh.data = (
            pda.concat(sh_list)
            .reset_index()
            .set_index(["date", "degree", "order"])
            .sort_index()
        )
        self_sh.update()

        if inplace:
            self.unit = self_sh.unit
            self.format = self_sh.format
            self.processing = self_sh.processing
            self.__class__ = GRACECollectionSH
            self.data = self_sh.data  # type: ignore
            self.update()
        return self_sh

    def to_float32(self) -> None:
        """Downcast the grid data to float32 in place.

        A processing step is appended and :meth:`update` is called.

        Returns
        -------
        None
        """
        self.data = float64to32(self.data)
        self.processing.append("Converted data to float32")
        self.update()

    def from_xarray(self, xarray_obj: xr.DataArray | xr.Dataset) -> Self:
        """Populate the collection from an existing xarray object.

        The object is stored as the ``ewh`` variable; a zero ``sigma_ewh`` is
        added when absent, ``date`` coordinates are converted to
        :class:`datetime.date`, and ``format`` is set to ``"Grid"``.

        Parameters
        ----------
        xarray_obj : xarray.DataArray or xarray.Dataset
            The equivalent-water-height grid.

        Returns
        -------
        GRACECollectionGrid
            This instance, updated.
        """
        if "date" in xarray_obj.coords:
            date_vals = pda.to_datetime(xarray_obj.date.values).date
            xarray_obj = xarray_obj.assign_coords(date=("date", date_vals))

        self.data = xarray_obj.rename("ewh").to_dataset()
        if "sigma_ewh" not in self.data:
            self.data["sigma_ewh"] = abs(self.data["ewh"]) * 0

        self.format = "Grid"

        self.update()
        return self

    @classmethod
    def read_xyz(cls, filename: str) -> Self:
        """Read a gridded collection from an XYZ file (metadata header + CSV body).

        Extends :meth:`GRACECollection.read_xyz` by also reading the tabular
        body (indexed by its first three columns) into an
        :class:`xarray.Dataset` and converting the ``date`` values to
        :class:`datetime.date`.

        Parameters
        ----------
        filename : str
            Path to the XYZ file.

        Returns
        -------
        GRACECollectionGrid
            The populated collection.
        """
        self = super().read_xyz(filename)

        with open(filename) as f:
            lines = f.readlines()
            i = 0
            while i < len(lines) and lines[i].startswith("#"):
                i += 1

        self.data = pda.read_csv(
            filename, sep=",", header=i, index_col=[0, 1, 2]
        ).to_xarray()
        self.data["date"] = list(
            map(
                lambda x: datetime.datetime.strptime(x, "%Y-%m-%d").date(),
                self.data.date.values,
            )
        )
        self.update()
        return self


def grace_grid2mean(
    grace_collection_grid_list: list[GRACECollectionGrid],
) -> GRACECollectionGrid:
    """Average several gridded collections into a single one.

    All inputs must share the same missions, product type, format and unit. The
    output ``ewh`` is the arithmetic mean across solutions. Its ``sigma_ewh``
    combines, in quadrature, the propagated formal errors (assuming independent
    errors) and the inter-solution standard error of the mean.

    Parameters
    ----------
    grace_collection_grid_list : list of GRACECollectionGrid
        Collections to average. Must contain at least one element.

    Returns
    -------
    GRACECollectionGrid
        The averaged collection, with merged metadata and a nested processing
        history.

    Raises
    ------
    ValueError
        If the list is empty or the collections are not mutually consistent.
    """
    if not grace_collection_grid_list:
        raise ValueError("grace_collection_grid_list must contain at least one dataset")

    grace_grid_mean = grace_collection_grid_list[0].copy()
    temp_processing = {", ".join(grace_grid_mean.releases): grace_grid_mean.processing}
    temp_data = [grace_grid_mean.data]

    for grace_collection_grid in grace_collection_grid_list[1:]:
        if grace_collection_grid_list[0].missions != grace_collection_grid.missions:
            raise ValueError("Missions of the datasets must be the same")
        if grace_collection_grid_list[0].type != grace_collection_grid.type:
            raise ValueError(
                "Type of the datasets must be the same (GSM, GAA, GAC, ...)"
            )
        if grace_collection_grid_list[0].format != grace_collection_grid.format:
            raise ValueError("Format of the datasets must be the same (Grid, SH, ...)")
        if grace_collection_grid_list[0].unit != grace_collection_grid.unit:
            raise ValueError("Unit of the datasets must be the same")

    for grace_collection_grid in grace_collection_grid_list[1:]:
        grace_grid_mean.centers += deepcopy(grace_collection_grid.centers)
        grace_grid_mean.releases += deepcopy(grace_collection_grid.releases)
        grace_grid_mean.missing_date += deepcopy(grace_collection_grid.missing_date)
        grace_grid_mean.interpolated_date = list(
            grace_grid_mean.interpolated_date
        ) + list(grace_collection_grid.interpolated_date)

        if len(tuple(grace_grid_mean.outliers_date.sizes.values())) != 0:
            grace_grid_mean.outliers_date = xr.merge(
                [
                    grace_grid_mean.outliers_date,
                    deepcopy(grace_collection_grid.outliers_date),
                ]
            )

        temp_processing[", ".join(grace_collection_grid.releases)] = deepcopy(
            grace_collection_grid.processing
        )
        temp_data.append(deepcopy(grace_collection_grid.data))

    grace_grid_mean.centers = list(set(grace_grid_mean.centers))
    grace_grid_mean.releases = list(set(grace_grid_mean.releases))
    grace_grid_mean.processing = [temp_processing, "Average datasets"]
    grace_grid_mean.missing_date = list(set(grace_grid_mean.missing_date))
    grace_grid_mean.interpolated_date = list(set(grace_grid_mean.interpolated_date))

    # Build a stack of solutions to average EWH and combine uncertainties explicitly.
    stacked_data = xr.concat(temp_data, dim="solution")
    n_solutions = stacked_data.sizes["solution"]

    # Arithmetic mean of the signal across solutions.
    ewh_mean = stacked_data["ewh"].mean(dim="solution")

    # Propagated uncertainty of the mean assuming independent formal errors.
    sigma_prop = (
        np.sqrt((stacked_data["sigma_ewh"] ** 2).sum(dim="solution")) / n_solutions
    )

    # Inter-solution spread mapped to the mean uncertainty (SEM).
    # ddof=1 is used only when at least 2 solutions are available.
    if n_solutions > 1:
        sigma_spread = stacked_data["ewh"].std(dim="solution", ddof=1) / np.sqrt(
            n_solutions
        )
    else:
        sigma_spread = xr.zeros_like(ewh_mean)

    # Conservative combination: propagated formal errors + inter-solution spread.
    sigma_mean = np.sqrt(sigma_prop**2 + sigma_spread**2)

    grace_grid_mean.data = xr.Dataset({"ewh": ewh_mean, "sigma_ewh": sigma_mean})
    grace_grid_mean.update()

    return grace_grid_mean
