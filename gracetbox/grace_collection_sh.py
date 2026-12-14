"""Time series of GRACE / GRACE-FO spherical-harmonic solutions."""

from __future__ import annotations

import datetime
import os
from copy import deepcopy
from typing import TYPE_CHECKING, Self

import numpy as np
import pandas as pda
import xarray as xr
from tqdm.autonotebook import tqdm

from . import GRACECollection, GRACESHFile
from .analysis import model_poly1_n_2sins
from .config import _Love_number_file
from .sh import ewh_sh2ewh_grid, geopotential_sh2ewh_sh
from .sh.conversion import GridUncertaintyMethod, validate_grid_uncertainty_method
from .utils import (
    available_cpus,
    date_datetime2decimal_year,
    multiprocessing_context,
    worker_multi_args,
)

if TYPE_CHECKING:
    from . import GRACECollectionGrid

here_dir = os.path.dirname(os.path.abspath(__file__))

_G_SH_MODEL_DATA: pda.DataFrame | None = None
_G_SH_MODEL_DECIMAL_YEARS: np.ndarray | None = None


def _init_sh_model_worker(data: pda.DataFrame, decimal_years: np.ndarray) -> None:
    global _G_SH_MODEL_DATA, _G_SH_MODEL_DECIMAL_YEARS
    _G_SH_MODEL_DATA = data
    _G_SH_MODEL_DECIMAL_YEARS = decimal_years


def _pool_sh_model_worker(task: tuple[int, int, str]) -> dict:
    if _G_SH_MODEL_DATA is None or _G_SH_MODEL_DECIMAL_YEARS is None:
        raise RuntimeError("Spherical-harmonic model worker is not initialized")

    degree, order, coef = task
    model, _ = model_poly1_n_2sins(
        _G_SH_MODEL_DATA.loc[:, degree, order][coef].values,
        _G_SH_MODEL_DECIMAL_YEARS,
        _G_SH_MODEL_DATA.loc[:, degree, order][f"sigma_{coef}"].values,
    )
    model["degree"] = degree
    model["order"] = order
    model["coef"] = coef
    return model


class GRACECollectionSH(GRACECollection):
    """A GRACE / GRACE-FO collection stored as spherical-harmonic coefficients.

    The ``data`` payload is a :class:`pandas.DataFrame` indexed by
    ``("date", "degree", "order")`` (or ``("degree", "order")`` for a single
    epoch) with columns ``C``, ``S``, ``sigma_C`` and ``sigma_S``. In addition
    to the base metadata this class tracks the minimum and maximum degrees
    ``lmin`` and ``lmax``.

    It adds operations on the coefficient set: building a collection from a
    directory of individual solution files, merging two collections, temporal
    mean removal, per-coefficient model fitting, and conversion to an
    equivalent-water-height grid.
    """

    data: pda.DataFrame

    def __init__(self, in_dir: str = "") -> None:
        super().__init__()
        self.lmin: int = 0
        self.lmax: int = 0

        if in_dir:
            self.from_grace_sh_files(in_dir)

    def __str__(self) -> str:
        """Return the base summary completed with ``lmin`` and ``lmax``."""
        desc_string_list = super().__str__().split("\n")

        i = 0
        while "Unit" not in desc_string_list[i]:
            i += 1

        desc_string_list.insert(i + 1, "{:>25} : {}".format("lmax", self.lmax))
        desc_string_list.insert(i + 1, "{:>25} : {}".format("lmin", self.lmin))
        desc_string = "\n".join(desc_string_list)

        return desc_string

    def from_grace_sh_files(self, in_dir: str) -> None:
        """Populate the collection from a directory of individual solution files.

        Every file in ``in_dir`` is read as a :class:`~gracetbox.GRACESHFile`;
        all files must belong to the same dataset. Only files centred on the
        15th of the month are kept. The coefficient tables are read in parallel
        and concatenated, and the missing months inside the covered span are
        recorded in ``missing_date``.

        Parameters
        ----------
        in_dir : str
            Directory containing the solution files.

        Returns
        -------
        None
        """
        grace_sh_files, missions = [], []
        for file in os.listdir(in_dir):
            grace_sh_files.append(GRACESHFile(os.path.join(in_dir, file)))

            assert grace_sh_files[-1].is_from_same_dataset(grace_sh_files[0]), (
                "All files must be from the same dataset"
            )

            if grace_sh_files[-1].mission not in missions:
                missions.append(grace_sh_files[-1].mission)

        grace_sh_files = list(
            filter(lambda x: x.middle_month_date.day == 15, grace_sh_files)
        )

        self.type = grace_sh_files[0].type
        self.missions = missions
        self.centers = [grace_sh_files[-1].centre]
        self.releases = [f"{grace_sh_files[-1].centre} {grace_sh_files[-1].release}"]
        self.format = "Spherical Harmonics coefficients"
        self.unit = "Stockes Coefficients [no unit]"
        self.lmax = grace_sh_files[0].lmax

        if len(grace_sh_files) > 1:
            with multiprocessing_context().Pool(available_cpus()) as pool:
                data = list(
                    tqdm(
                        pool.imap_unordered(GRACESHFile.read_data, grace_sh_files),
                        desc=f"Reading data for {self.releases[0]}",
                        total=len(grace_sh_files),
                        smoothing=0,
                    )
                )

            self.data = pda.concat(data).sort_index()
            self.update()

            date_min = min(self.date)
            date_max = max(self.date)

            self.missing_date = [
                datetime.date(year, month, 15)
                for year in range(date_min.year, date_max.year + 1)
                for month in range(1, 13)
            ]
            self.missing_data = list(set(self.missing_date))
            self.missing_date = list(
                filter(
                    lambda date: (
                        date not in self.date and date >= date_min and date <= date_max
                    ),
                    self.missing_date,
                )
            )

    def merge(self, other) -> None:
        """Merge another spherical-harmonic collection into this one, in place.

        Both collections must agree on type, format, centres, unit, ``lmin`` and
        ``lmax``. The coefficient tables are concatenated, missions and releases
        are extended, and the missing months (those of each collection plus any
        gap between their spans) are recombined into ``missing_date``.

        Parameters
        ----------
        other : GRACECollectionSH
            The collection to merge in.

        Returns
        -------
        None
        """
        assert self.type == other.type, "Both collections must have the same type"
        assert self.format == other.format, "Both collections must have the same format"
        assert self.centers == other.centers, (
            "Both collections must have the same center"
        )
        assert self.unit == other.unit, "Both collections must have the same unit"
        assert self.lmin == other.lmin, "Both collections must have the same lmin"
        assert self.lmax == other.lmax, "Both collections must have the same lmax"

        date_min = min([max(self.date), max(other.date)])
        date_max = max([min(self.date), min(other.date)])

        self.missions.extend(other.missions)
        self.releases.extend(other.releases)
        self.data = pda.concat([self.data, other.data]).sort_index()
        self.update()

        missing_date = [
            datetime.date(year, month, 15)
            for year in range(date_min.year, date_max.year + 1)
            for month in range(1, 13)
        ]
        missing_date = list(
            filter(
                lambda date: (
                    date not in self.date and date >= date_min and date <= date_max
                ),
                missing_date,
            )
        )

        self.missing_date.extend(
            other.missing_date
        )  # Combine missing dates of both collections
        self.missing_date.extend(missing_date)  # Add missing dates in the middle period
        self.missing_date = list(sorted(list(set(self.missing_date))))

    def update(self) -> None:
        """Normalise the coefficient table and refresh derived metadata.

        De-duplicates ``missions`` and ``releases``, recomputes ``lmin`` /
        ``lmax``, ensures ``sigma_C`` / ``sigma_S`` columns exist, restores the
        ``("date", "degree", "order")`` (or ``("degree", "order")``) index and
        sort order, refreshes ``date``, then delegates to
        :meth:`GRACECollection.update`.
        """
        self.missions = list(sorted(list(set(self.missions))))
        self.releases = list(sorted(list(set(self.releases))))
        self.lmin = self.data.index.get_level_values("degree").min()
        self.lmax = self.data.index.get_level_values("degree").max()

        if "sigma_C" not in self.data.columns or "sigma_S" not in self.data.columns:
            self.data["sigma_C"] = 0
            self.data["sigma_S"] = 0
        if self.data.index.names != [
            "date",
            "degree",
            "order",
        ] or self.data.index.names != ["degree", "order"]:
            if "date" in self.data.index.names:
                self.data = self.data.reset_index().set_index(
                    ["date", "degree", "order"]
                )
            else:
                self.data = self.data.reset_index().set_index(["degree", "order"])
        self.data = self.data.sort_index()
        if "date" in self.data.index.names:
            self.date = self.data.index.get_level_values("date").unique().tolist()
        super().update()

    def remove_mean(self):
        """Subtract the temporal mean of each coefficient, in place.

        The mean of ``C`` and ``S`` is computed per ``(degree, order)`` and
        removed. A processing step is appended and :meth:`update` is called.

        Returns
        -------
        None
        """
        self.data[["C", "S"]] -= (
            self.data[["C", "S"]].groupby(["degree", "order"]).mean()
        )
        self.processing += ["Remove temporal mean"]
        self.update()

    def __to_sh_ewh(
        self, inplace: bool = False, love_number_file: str = _Love_number_file
    ) -> Self:
        self_data = self.copy()
        self_data.data = geopotential_sh2ewh_sh(
            self_data.data, love_number_file=love_number_file
        )

        self_data.unit = "Equivalent Water Height [cm]"
        self_data.processing += ["Converted to EWH"]
        self_data.update()
        if inplace:
            self = self_data.copy()
            self.update()
        return self_data

    @classmethod
    def read_xyz(cls, filename: str) -> Self:
        """Read a spherical-harmonic collection from an XYZ file.

        Extends :meth:`GRACECollection.read_xyz` by also reading the tabular
        body (indexed by its first three columns) into ``data``, converting the
        ``date`` values to :class:`datetime.date` and restoring the
        ``("date", "degree", "order")`` index.

        Parameters
        ----------
        filename : str
            Path to the XYZ file.

        Returns
        -------
        GRACECollectionSH
            The populated collection.
        """
        self = super().read_xyz(filename)

        with open(filename) as f:
            lines = f.readlines()
            i = 0
            while lines[i].startswith("#") and i < len(lines):
                i += 1

        self.data = (
            pda.read_csv(filename, sep=",", header=i, index_col=[0, 1, 2])
            .sort_index()
            .reset_index()
        )
        self.data["date"] = list(
            map(
                lambda x: datetime.datetime.strptime(x, "%Y-%m-%d").date(),
                self.data.date.values,
            )
        )
        self.data = self.data.set_index(["date", "degree", "order"]).sort_index()
        self.update()
        return self

    def to_grid(
        self,
        interval: float = 1,
        lat_max: float | None = None,
        lat_min: float | None = None,
        lon_max: float | None = None,
        lon_min: float | None = None,
        love_number_file: str = _Love_number_file,
        inplace: bool = False,
        uncertainty_method: GridUncertaintyMethod = "analytic",
        n_mc: int | None = None,
    ) -> GRACECollectionGrid:
        """Convert SH coefficients to an EWH grid.

        uncertainty_method: 'analytic' (exact for independent coefficient uncertainties), 'approx'
        (fast first-order linear approximation) or 'none' (sigma set to zero).
        """
        from . import GRACECollectionGrid

        if lat_max is None:
            lat_max = 90 - interval / 2
        if lat_min is None:
            lat_min = -90 + interval / 2
        if lon_max is None:
            lon_max = 180 - interval / 2
        if lon_min is None:
            lon_min = -180 + interval / 2

        if self.unit == "Stockes Coefficients [no unit]":
            self_ewh = self.__to_sh_ewh(
                love_number_file=love_number_file, inplace=False
            )
        else:
            self_ewh = self.copy()

        uncertainty_method = validate_grid_uncertainty_method(uncertainty_method)

        queue = []
        for date in self_ewh.data.index.get_level_values("date").unique().to_list():
            queue.append(
                [
                    ewh_sh2ewh_grid,
                    (
                        self_ewh[date].data,
                        interval,
                        lat_max,
                        lat_min,
                        lon_max,
                        lon_min,
                        n_mc,
                        uncertainty_method,
                    ),
                ]
            )
        grid_list = []
        with multiprocessing_context().Pool(available_cpus()) as pool:
            grid_list: list[xr.Dataset] = list(
                tqdm(
                    pool.imap(worker_multi_args, queue, chunksize=5),
                    desc=f"Converting {', '.join(self_ewh.releases):} to EWH Grid...",
                    total=len(queue),
                    smoothing=0,
                )
            )

        self_grid = GRACECollectionGrid()

        self_grid.name = deepcopy(self_ewh.name)
        self_grid.missions = deepcopy(self_ewh.missions)
        self_grid.type = deepcopy(self_ewh.type)
        self_grid.centers = deepcopy(self_ewh.centers)
        self_grid.releases = deepcopy(self_ewh.releases)
        self_grid.processing = deepcopy(self_ewh.processing)
        self_grid.missing_date = deepcopy(self_ewh.missing_date)

        self_grid.unit = "Equivalent Water Height [cm]"
        self_grid.format = "Grid"
        self_grid.processing += ["Converted to Grid"]
        self_grid.data = xr.concat(grid_list, pda.Index(self_ewh.date, name="date"))
        self_grid.update()

        if inplace:
            self.unit = self_grid.unit
            self.format = self_grid.format
            self.processing = self_grid.processing
            self.__class__ = GRACECollectionGrid
            self.data = self_grid.data  # type: ignore
            self.update()
        return self_grid

    def to_xyz(self, filename: str, header: str = "") -> None:
        """Write the coefficient table as CSV and prepend the metadata header.

        The ``data`` frame is written to ``filename`` as CSV, then the base
        :meth:`GRACECollection.to_xyz` prepends the ``#`` metadata lines.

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
        self.data.to_csv(filename, sep=",", header=True, index=True)

        super().to_xyz(filename, header)

    def model(self) -> dict:
        """Fit a temporal model to every spherical-harmonic coefficient.

        :func:`~gracetbox.analysis.model_poly1_n_2sins` (offset, trend,
        annual and semi-annual sinusoids) is fitted in parallel to the time
        series of each ``C`` and ``S`` coefficient, weighted by its formal
        error.

        Returns
        -------
        dict
            Mapping from model-parameter name to a :class:`pandas.DataFrame`
            indexed by ``(degree, order)`` with columns ``C`` and ``S`` holding
            that parameter's estimate for each coefficient.
        """
        decimal_years = np.vectorize(date_datetime2decimal_year)(
            self.data.index.get_level_values("date").unique().to_list()
        )

        queue: list[tuple[int, int, str]] = []
        degree_index = self.data.index.get_level_values("degree")
        lmin, lmax = degree_index.min(), degree_index.max()
        for degree in range(lmin, lmax + 1):
            for order in range(0, degree + 1):
                for coef in ["C", "S"]:
                    queue.append((degree, order, coef))

        n_workers = available_cpus()
        chunksize = max(1, len(queue) // n_workers)
        with multiprocessing_context().Pool(
            processes=n_workers,
            initializer=_init_sh_model_worker,
            initargs=(self.data, decimal_years),
        ) as pool:
            results = list(
                tqdm(
                    pool.imap_unordered(
                        _pool_sh_model_worker, queue, chunksize=chunksize
                    ),
                    desc="Computing model for each point",
                    total=len(queue),
                    smoothing=0,
                )
            )

        results = (
            pda.DataFrame(results)
            .set_index(["degree", "order", "coef"])
            .sort_index()
            .fillna(0)
        )
        results_dict = {
            key: pda.concat(
                [
                    results[key].loc[:, :, "C"].rename("C"),
                    results[key].loc[:, :, "S"].rename("S"),
                ],
                axis=1,
            )
            for key in list(results.columns)
        }

        return results_dict
