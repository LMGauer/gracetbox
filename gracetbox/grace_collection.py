"""Base class shared by spherical-harmonic and gridded collections."""

import copy
import datetime
import pickle

import pandas as pda
import xarray as xr
from typing_extensions import Self

from .utils.utils_fct import list_date2periods_str, print_processings


class GRACECollection:
    """Base container for a set of GRACE / GRACE-FO solutions.

    Holds the descriptive metadata shared by every representation (missions,
    product type, processing centres, releases, name, format, unit and the list
    of processing steps applied), the date bookkeeping (available, missing and
    interpolated dates, outlier mask) and the ``data`` payload itself. The
    payload is a :class:`pandas.DataFrame` for spherical harmonics or an
    :class:`xarray.Dataset` for grids.

    This class is meant to be subclassed by
    :class:`~gracetbox.GRACECollectionSH` and
    :class:`~gracetbox.GRACECollectionGrid`; several methods are placeholders
    overridden there. It supports ``+`` and ``-`` between two collections of the
    same format and unit (values are combined element-wise and formal errors are
    added in quadrature) and ``collection[key]`` slicing of the underlying data.
    """

    def __init__(self) -> None:
        self.missions: list[str] = []  # GRACE, GRACE-FO, ...
        self.type: str = ""  # GAA, GAC, GSM, ...
        self.centers: list[str] = []  # CSR, JPL, GFZ, ...
        self.releases: list[str] = []  # CSR RL06.2, JPL RL06, GFZ RL06, ...
        self.name: str = ""  # GRACE, GRACE-FO, ...
        self.format: str = ""  # SH, Grid, ...
        self.unit: str = ""  # Stockes Coefficients, EWH [cm], ...
        self.processing: list[
            str | dict
        ] = []  # for listing processing steps done : Remove mean, Remove trend, DDK5 filtered, interpolated, ...

        self.date: list[datetime.date] = []  # List of dates
        self.missing_date: list[datetime.date] = []
        self.interpolated_date: list[datetime.date] = []
        self.outliers_date: xr.DataArray | xr.Dataset = (
            xr.DataArray()
        )  # Spatial DataArray with date, lat, lon coordinates and boolean values
        self.data: pda.DataFrame | xr.Dataset

    def __str__(self) -> str:
        """Return a readable summary of the metadata, dates and data."""
        line_format = "{:>25} : {}\n"
        desc_string = ""
        if self.name:
            desc_string += line_format.format("Name", self.name)
        if self.missions:
            desc_string += line_format.format("Missions", ", ".join(self.missions))
        if self.type:
            desc_string += line_format.format("Type", self.type)
        if self.centers:
            desc_string += line_format.format("Centers", ", ".join(self.centers))
        if self.releases:
            desc_string += line_format.format("Release", ", ".join(self.releases))
        if self.format:
            desc_string += line_format.format("Format", self.format)
        if self.unit:
            desc_string += line_format.format("Unit", self.unit)

        desc_string += "{:>25} : {}".format(
            "Processing steps", print_processings(self.processing)[28:]
        )

        desc_string += "\n"
        period = []
        if self.date:
            period = [
                self.date[0].strftime("%Y-%m-%d"),
                self.date[-1].strftime("%Y-%m-%d"),
            ]
            if len(self.date) > 1:
                desc_string += "{:>25} : {} -> {}\n".format("Timespan", *period)
            else:
                desc_string += line_format.format("Timespan", *period)
        if self.date:
            desc_string += line_format.format("Dates", list_date2periods_str(self.date))
        if self.missing_date:
            desc_string += line_format.format(
                "Missing dates (initial)", list_date2periods_str(self.missing_date)
            )
        if self.interpolated_date:
            desc_string += line_format.format(
                "Interpolated dates", list_date2periods_str(self.interpolated_date)
            )
        if self.data is not None:
            desc_string += line_format.format("Data", "\n" + str(self.data))
        return desc_string

    def __repr__(self) -> str:
        """Return the same summary as :meth:`__str__`."""
        return self.__str__()

    def __getitem__(self, key) -> Self:
        """Return a copy restricted to ``self.data.loc[key]``."""
        self_slice = self.copy()
        self_slice.data = self.data.loc[key]
        self_slice.update()
        return self_slice

    def _clone_metadata_for_binary_op(self) -> Self:
        """Create a lightweight clone for arithmetic ops without deep-copying data."""
        self_clone = copy.copy(self)

        # Copy mutable metadata containers to avoid aliasing side-effects.
        self_clone.missions = list(self.missions)
        self_clone.centers = list(self.centers)
        self_clone.releases = list(self.releases)
        self_clone.processing = list(self.processing)
        self_clone.date = list(self.date)
        self_clone.missing_date = list(self.missing_date)
        self_clone.interpolated_date = list(self.interpolated_date)

        # Keep this light: no deep copy of grid outlier masks.
        if isinstance(self.outliers_date, (xr.DataArray, xr.Dataset)):
            self_clone.outliers_date = self.outliers_date.copy(deep=False)
        else:
            self_clone.outliers_date = self.outliers_date

        return self_clone

    def __add__(self, other: Self) -> Self:
        """Add two collections of the same format and unit.

        Formal errors are combined in quadrature.
        """
        import numpy as np
        import xarray as xr

        assert self.format == other.format, (
            "Format of the datasets must be the same (Grid, SH, ...)"
        )
        assert self.unit == other.unit, "Unit of the datasets must be the same"

        self_copy = self._clone_metadata_for_binary_op()

        # Add data
        self_copy.data = self.data + other.data

        # Propagate uncertainties: σ_result = √(σ_1² + σ_2²)
        if isinstance(self_copy.data, xr.Dataset) and "sigma_ewh" in self_copy.data:
            # Grid format
            sigma_self = self.data["sigma_ewh"]
            sigma_other = other.data["sigma_ewh"]
            self_copy.data["sigma_ewh"] = np.sqrt(sigma_self**2 + sigma_other**2)
        elif isinstance(self_copy.data, pda.DataFrame):
            # SH format
            if "sigma_C" in self_copy.data.columns and "sigma_C" in other.data.columns:
                sigma_C_self = self.data["sigma_C"]
                sigma_C_other = other.data["sigma_C"]
                self_copy.data["sigma_C"] = np.sqrt(sigma_C_self**2 + sigma_C_other**2)
            if "sigma_S" in self_copy.data.columns and "sigma_S" in other.data.columns:
                sigma_S_self = self.data["sigma_S"]
                sigma_S_other = other.data["sigma_S"]
                self_copy.data["sigma_S"] = np.sqrt(sigma_S_self**2 + sigma_S_other**2)

        self_copy.processing.append(f"Add {other.processing}")
        self_copy.name = f"{self.name} + {other.name}"
        self_copy.update()
        return self_copy

    def __sub__(self, other: Self) -> Self:
        """Subtract two collections of the same format and unit.

        Formal errors are combined in quadrature.
        """
        import numpy as np
        import xarray as xr

        assert self.format == other.format, (
            "Format of the datasets must be the same (Grid, SH, ...)"
        )
        assert self.unit == other.unit, "Unit of the datasets must be the same"

        self_copy = self._clone_metadata_for_binary_op()

        # Subtract data
        self_copy.data = self.data - other.data

        # Propagate uncertainties: σ_result = √(σ_1² + σ_2²)
        if isinstance(self_copy.data, xr.Dataset) and "sigma_ewh" in self_copy.data:
            # Grid format
            sigma_self = self.data["sigma_ewh"]
            sigma_other = other.data["sigma_ewh"]
            self_copy.data["sigma_ewh"] = np.sqrt(sigma_self**2 + sigma_other**2)
        elif isinstance(self_copy.data, pda.DataFrame):
            # SH format
            if "sigma_C" in self_copy.data.columns and "sigma_C" in other.data.columns:
                sigma_C_self = self.data["sigma_C"]
                sigma_C_other = other.data["sigma_C"]
                self_copy.data["sigma_C"] = np.sqrt(sigma_C_self**2 + sigma_C_other**2)
            if "sigma_S" in self_copy.data.columns and "sigma_S" in other.data.columns:
                sigma_S_self = self.data["sigma_S"]
                sigma_S_other = other.data["sigma_S"]
                self_copy.data["sigma_S"] = np.sqrt(sigma_S_self**2 + sigma_S_other**2)

        self_copy.processing.append(f"Subtract {other.processing}")
        self_copy.name = f"{self.name} - {other.name}"
        self_copy.update()
        return self_copy

    def update(self) -> None:
        """Refresh derived metadata.

        Sets ``name`` from the sole processing centre when it is still empty,
        and sorts ``date`` and ``missing_date`` in place.
        """
        if not self.name and len(self.centers) == 1:
            self.name += self.centers[0]

        self.date = list(sorted(self.date))
        self.missing_date = list(sorted(self.missing_date))

    def copy(self) -> Self:
        """Return a deep copy of the collection.

        Returns
        -------
        GRACECollection
            An independent deep copy.
        """
        return copy.deepcopy(self)

    @classmethod
    def read_pickle(cls, filename: str, inplace: bool = False) -> Self:
        """Load a collection previously written with :meth:`to_pickle`.

        Parameters
        ----------
        filename : str
            Path to the pickle file.
        inplace : bool, optional
            Accepted for signature compatibility but currently unused. Default
            is ``False``.

        Returns
        -------
        GRACECollection
            The unpickled collection, with :meth:`update` already called.
        """
        with open(filename, "rb") as f:
            data = pickle.load(f)
            data.update()
        return data

    def to_pickle(self, filename: str) -> None:
        """Serialise the collection to a pickle file.

        :meth:`update` is called before writing.

        Parameters
        ----------
        filename : str
            Destination path.

        Returns
        -------
        None
        """
        self.update()
        with open(filename, "wb") as f:
            pickle.dump(self, f)

    def read_csv(self):
        """Read a collection from a CSV file.

        Placeholder; not implemented yet.
        """
        pass

    def read_tiff(self):
        """Read a collection from a TIFF file.

        Placeholder; not implemented yet.
        """
        pass

    @classmethod
    def read_xyz(cls, filename: str) -> Self:
        """Build a collection from the metadata header of an XYZ text file.

        Only the leading ``#``-prefixed ``key : value`` lines are parsed; each
        key becomes an attribute of the returned instance and date-like values
        are converted to :class:`datetime.date`. The tabular ``data`` payload is
        not read here (subclasses extend this method to do so).

        Parameters
        ----------
        filename : str
            Path to the XYZ file.

        Returns
        -------
        GRACECollection
            A new instance populated from the header.
        """
        self = cls()

        with open(filename) as f:
            lines = f.readlines()
            i = 0
            while i < len(lines) and lines[i].startswith("#"):
                key, value = lines[i][1:].split(":")
                key = key.strip()
                value = value.strip().split(", ")
                if len(value) == 1:
                    value = value[0]
                if "date" in key:
                    value = list(
                        map(
                            lambda x: datetime.datetime.strptime(x, "%Y-%m-%d").date(),
                            value,
                        )
                    )
                self.__dict__[key] = value
                i += 1

        return self

    def to_xyz(self, filename: str, header: str = "") -> None:
        """Prepend the collection metadata as comment lines to an existing file.

        Every metadata attribute (except ``data``, ``date`` and
        ``outliers_date``) is written as a ``#``-prefixed line at the top of
        ``filename``, ahead of its current content.

        Parameters
        ----------
        filename : str
            Path to an existing file to prepend the header to.
        header : str, optional
            Extra free-text line written first, if non-empty. Default is ``""``.

        Returns
        -------
        None
        """
        with open(filename, "r+") as f:
            data = f.read()
            f.seek(0)

            if header:
                f.write(f"# {header}\n")

            for key in self.__dict__:
                if key not in ["data", "date", "outliers_date"]:
                    if isinstance(self.__dict__[key], list):
                        if key == "processing":
                            processing_text = "\n#" + print_processings(
                                self.__dict__[key]
                            ).replace("\n", "\n#")
                            f.write(
                                f"# {key[0].upper() + key[1:]} : {processing_text}\n"
                            )

                        else:
                            key_value_sorted = list(sorted(self.__dict__[key]))

                            if len(self.__dict__[key]) > 0:
                                if isinstance(key_value_sorted[0], datetime.date):
                                    key_value_sorted = list(
                                        map(
                                            lambda x: x.strftime("%Y-%m-%d"),
                                            key_value_sorted,
                                        )
                                    )
                                elif isinstance(key_value_sorted[0], float):
                                    key_value_sorted = [
                                        f"{val:.6f}" for val in key_value_sorted
                                    ]

                            if "missing_date" in key:
                                f.write(
                                    f"# {key[0].upper() + key[1:]} (initial) : {', '.join(key_value_sorted)}\n"
                                )
                            else:
                                f.write(
                                    f"# {key[0].upper() + key[1:]} : {', '.join(key_value_sorted)}\n"
                                )
                    else:
                        f.write(
                            f"# {key[0].upper() + key[1:]} : {self.__dict__[key]}\n"
                        )

            f.write("#\n")

            f.write(data)

    def model(self):
        """Fit a parametric model to the collection.

        Placeholder on the base class; implemented by subclasses.
        """
        pass

    def to_csv(self):
        """Write the collection to a CSV file.

        Placeholder; not implemented yet.
        """
        pass

    def to_tiff(self):
        """Write the collection to a TIFF file.

        Placeholder; not implemented yet.
        """
        pass

    def to_netcdf(self, filename: str):
        """Write the collection to a NetCDF file.

        Placeholder; not implemented yet.

        Parameters
        ----------
        filename : str
            Destination path.
        """
        pass

    def plot_sh(self):
        """Plot the spherical-harmonic content of the collection.

        Placeholder; not implemented yet.
        """
        pass

    def plot_ts(self):
        """Plot a time series from the collection.

        Placeholder; not implemented yet.
        """
        pass

    def remove_trend(self):
        """Remove a fitted trend from the collection.

        Placeholder; not implemented yet.
        """
        pass

    def remove_mean(self):
        """Remove the temporal mean from the collection.

        Placeholder; not implemented yet.
        """
        pass
