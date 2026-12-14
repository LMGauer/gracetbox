"""Reading of a single Level-2 spherical-harmonic solution file.

Detects the file format, parses the metadata encoded in the file name and
header, and reads the ``C`` / ``S`` coefficients with their formal errors.
"""

import datetime
import logging
import os
import warnings

import numpy as np
import pandas as pda
from dateutil.relativedelta import relativedelta

from .utils import date_middle_month


class GRACESHFile:
    """A single GRACE / GRACE-FO spherical-harmonic solution file.

    On construction the file name and, for some formats, its first lines are
    parsed to fill in the metadata: processing centre, file ``structure``
    (``"grcof2"`` or ``"gfc"``), product ``type``, ``mission``, ``release``,
    maximum degree ``lmax``, the covered ``period`` and its mid-month date, and
    the number of header rows to skip when reading the coefficients. Empty files
    are detected and flagged. The coefficient table itself is read on demand by
    :meth:`read_data`.
    """

    def __init__(self, filename: str, verbose: bool = False) -> None:
        self.in_dir: str = os.path.dirname(filename)
        self.filename: str = os.path.basename(filename)
        self.absolute_filename: str = filename

        self.type: str = ""
        self.mission: str = ""
        self.centre: str = ""
        self.release: str = ""
        self.period: list[datetime.date] = []
        self.middle_month_date: datetime.date = datetime.date(1, 1, 1)
        self.lmax: int = 0
        self.structure: str = ""
        self.skip_rows: int = 0

        self.to_ignore: bool = False
        self.to_ignore_reason: str = ""
        self.out_dir: str = ""

        if "JPLEM" in self.filename:
            self.centre = "JPL"
            self.structure = "grcof2"
        elif "GFZOP" in self.filename:
            self.centre = "GFZ"
            self.structure = "grcof2"
        elif "UTCSR" in self.filename:
            self.centre = "CSR"
            self.structure = "grcof2"
        elif (
            "ITSG" in self.filename
            or self.filename.startswith("model_atmosphere")
            or self.filename.startswith("model_ocean")
            or self.filename.startswith("model_dealiasing")
            or self.filename.startswith("model_oceanBottomPressure")
        ) and ".gfc" in self.filename:
            self.centre = "ITSG"
            self.structure = "gfc"
        elif "COSTG" in self.filename and ".gfc" in self.filename:
            self.centre = "COST-G"
            self.structure = "gfc"
        if "CNESG" in self.filename:
            self.centre = "GRGS"
            self.structure = "grcof2"

        if os.path.getsize(os.path.join(self.in_dir, self.filename)) == 0:
            logging.error(
                f"Error: File {os.path.join(self.in_dir, self.filename)} is empty ! File is skipped."
            )
            warnings.warn(
                f"Error: File {os.path.join(self.in_dir, self.filename)} is empty ! File is skipped.",
                stacklevel=2,
            )
            return

        if self.structure == "grcof2" or (
            self.structure == "gfc" and self.centre == "COST-G"
        ):
            params = self.filename.replace(".gfc", "").replace(".txt", "").split("_")
            date_1, date_2 = params[1].split("-")
            date_1 = datetime.date(
                year=int(date_1[:4]), month=1, day=1
            ) + relativedelta(days=int(date_1[4:]) - 1)
            date_2 = datetime.date(
                year=int(date_2[:4]), month=1, day=1
            ) + relativedelta(days=int(date_2[4:]) - 1)
            self.period = [date_1, date_2]
            self.type = params[0][:3]

            match params[2]:
                case "GRAC":
                    self.mission = "GRACE"
                case "GRFO":
                    self.mission = "GRACE-FO"

            assert params[4][0] == "B" or params[4] == "TSVD"
            assert params[4].endswith("01") or params[4] == "TSVD"

            if params[4] == "TSVD":
                self.lmax = 90

            else:
                match params[4][1]:
                    case "A":
                        self.lmax = 60
                    case "B":
                        self.lmax = 96
                    case "C":
                        self.lmax = 180
                    case "D":
                        self.lmax = 30
                    case "F":
                        self.lmax = 90

            match params[5]:
                case "0200":
                    self.release = "RL02"
                case "0005":
                    self.release = "RL05"
                case "0500":
                    self.release = "RL05"
                case "0600":
                    self.release = "RL06"
                case "0601":
                    self.release = "RL06.1"
                case "0602":
                    self.release = "RL06.2"
                case "0603":
                    self.release = "RL06.3"

            with open(os.path.join(self.in_dir, self.filename)) as f:
                lines = f.readlines()
                i = 0
                while not lines[i].startswith("GRCOF2") and not lines[i].startswith(
                    "gfc"
                ):
                    i += 1
                self.skip_rows = i

        elif self.structure == "gfc":
            params = self.filename.replace(".gfc", "").split("_")

            date_1 = params[-1].split("-")
            date_1 = datetime.date(year=int(date_1[0]), month=int(date_1[1]), day=1)
            date_2 = date_1 + relativedelta(days=-1, months=1)
            self.period = [date_1, date_2]

            if "model" not in self.filename or "GSM" in self.filename:
                self.type = "GSM"
            else:
                if "atmosphere_" in self.filename:
                    self.type = "GAA"
                elif "ocean_" in self.filename:
                    self.type = "GAB"
                elif "dealiasing_" in self.filename:
                    self.type = "GAC"
                elif "oceanBottomPressure_" in self.filename:
                    self.type = "GAD"

            if self.type == "GSM":
                if self.centre == "ITSG":
                    self.lmax = int(params[-2][1:])

                    if params[1] == "operational":
                        self.release = "Grace_operational"
                        self.mission = "GRACE-FO"
                    elif "Grace" in params[0]:
                        self.release = params[0].split("-")[-1]
                        self.mission = "GRACE"

                with open(os.path.join(self.in_dir, self.filename)) as f:
                    lines = f.readlines()
                    i = 0
                    while not lines[i].startswith("gfc"):
                        i += 1
                    self.skip_rows = i

            elif self.type:
                if self.period[-1] > datetime.date(year=2018, month=1, day=1):
                    self.mission = "GRACE-FO"
                else:
                    self.mission = "GRACE"

                with open(os.path.join(self.in_dir, self.filename)) as f:
                    lines = f.readlines()

                    if "AOD1B" in lines[0]:
                        self.release = "AOD1B"
                    for i, line in enumerate(lines):
                        if "max_degree" in line:
                            self.lmax = int(line.split()[-1])
                        if line.startswith("gfc"):
                            self.skip_rows = i
                            break

        if len(self.period) == 2:
            self.middle_month_date = date_middle_month(self.period[0], self.period[1])
            if verbose and self.middle_month_date.day != 15:
                print(f"Warning: dataset is not centered on the month. \n {self:}")

    def __str__(self) -> str:
        """Return a readable summary of the file and of its parsed metadata."""
        desc_string = ""
        desc_string += "{:->25} : {}\n".format(" File", self.filename)
        desc_string += "{:>25} : {}\n".format("Input directory", self.in_dir)
        desc_string += "{:>25} : {}\n".format("Absolute path", self.absolute_filename)
        desc_string += "\n"
        desc_string += "{:>25} : {}\n".format("Ignore file", self.to_ignore)
        desc_string += "{:>25} : {}\n".format("Ignored reason", self.to_ignore_reason)
        desc_string += "{:>25} : {}\n".format("Output directory", self.out_dir)
        desc_string += "\n"
        desc_string += "{:>25} : {}\n".format("Type", self.type)
        desc_string += "{:>25} : {}\n".format("Mission", self.mission)
        desc_string += "{:>25} : {}\n".format("Processing centre", self.centre)
        desc_string += "{:>25} : {}\n".format("Version", self.release)
        desc_string += "{:>25} : {}\n".format("Degree max", self.lmax)

        if len(self.period) == 2:
            str_period = "{} -> {}".format(*self.period)
        else:
            str_period = f"{self.period}"

        desc_string += "{:>25} : {}\n".format("Timespan", str_period)
        desc_string += "{:>25} : {}\n".format("Middle date", self.middle_month_date)
        desc_string += "{:>25} : {}\n".format("Structure", self.structure)
        desc_string += "{:>25} : {}\n".format("Rows to skip", self.skip_rows)

        return desc_string

    def read_data(self) -> pda.DataFrame:
        """Read the spherical-harmonic coefficients from the file.

        Skips the header (``skip_rows``) and parses degree, order, ``C``, ``S``
        and, when present, ``sigma_C`` / ``sigma_S`` (set to zero for ``GA*``
        ``gfc`` files). Only coefficients of degree >= 2 are kept, indexed by
        ``("date", "degree", "order")`` with the file's mid-month date.

        Returns
        -------
        pandas.DataFrame
            The coefficient table, or an empty frame if the file cannot be
            parsed.
        """
        try:
            if self.type.startswith("GA") and self.structure == "gfc":
                (d, m, C, S) = np.loadtxt(
                    self.absolute_filename,
                    skiprows=self.skip_rows,
                    usecols=range(1, 5),
                    dtype="i,i,d,d",
                    unpack=True,
                )
                sigma_C = np.full_like(C, 0)
                sigma_S = np.full_like(S, 0)
            else:
                (d, m, C, S, sigma_C, sigma_S) = np.loadtxt(
                    self.absolute_filename,
                    skiprows=self.skip_rows,
                    usecols=range(1, 7),
                    dtype="i,i,d,d,d,d",
                    unpack=True,
                )
            data = (
                pda.DataFrame(
                    {
                        "date": self.middle_month_date,
                        "degree": d,
                        "order": m,
                        "C": C,
                        "S": S,
                        "sigma_C": sigma_C,
                        "sigma_S": sigma_S,
                    }
                )
                .set_index(["date", "degree", "order"])
                .sort_index()
                .query("degree >= 2")
            )
            return data
        except ValueError as e:
            logging.error(
                f"Error while reading file : {self.absolute_filename}. File is skipped."
            )
            print(self)
            print(e)
            return pda.DataFrame()

    def sort_dataset_outdir(self) -> None:
        """Decide whether the file should be ignored and set its output subpath.

        Sets ``to_ignore`` (with ``to_ignore_reason``) when the file is a
        ``GSM`` solution whose ``lmax`` is not 96, or when ``type``, ``release``
        or ``centre`` is undefined. Otherwise sets ``out_dir`` to
        ``"<type>/<release>/<centre>"``.

        Returns
        -------
        None
        """
        if self.type == "GSM" and self.lmax != 96:
            self.to_ignore = True
            self.to_ignore_reason = "Type is GSM but lmax is not 96"
        if not self.type:
            self.to_ignore = True
            self.to_ignore_reason = "Type is not defined"
        if not self.release:
            self.to_ignore = True
            self.to_ignore_reason = "Release is not defined"
        if not self.centre:
            self.to_ignore = True
            self.to_ignore_reason = "Centre is not defined"

        if not self.to_ignore:
            self.out_dir = os.path.join(self.type, self.release, self.centre)

    def is_from_same_dataset(self, other) -> bool:
        """Return whether two files belong to the same dataset.

        Two files match when their ``type``, ``centre``, ``release`` and
        ``lmax`` are all equal.

        Parameters
        ----------
        other : GRACESHFile
            The file to compare against.

        Returns
        -------
        bool
            ``True`` if the four identifying attributes match.
        """
        return (
            self.type == other.type
            and self.centre == other.centre
            and self.release == other.release
            and self.lmax == other.lmax
        )
