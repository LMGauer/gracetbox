"""Replacement of low-degree coefficients (degree 1, C20, C30).

Uses the technical notes TN-13 and TN-14 distributed with the GRACE /
GRACE-FO products.
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING, overload
from urllib.error import URLError

import pandas as pda

from ..config import cache_dir
from ..utils import (
    date_decimal_year2datetime,
    date_middle_month,
    date_yyyymmdd2datetime,
    download_data,
    list_date2periods_str,
    read_solutions_ini,
)

if TYPE_CHECKING:
    from .. import GRACECollectionSH

here_dir = os.path.dirname(os.path.abspath(__file__))
tn_correction_url_file = os.path.join(here_dir, "TN_13_TN_14.ini")


@overload
def replace_low_degrees(
    grace_collection_sh: GRACECollectionSH,
    coeff_list: list[str] = ...,
    verbose: bool = ...,
) -> GRACECollectionSH: ...
@overload
def replace_low_degrees(
    grace_collection_sh: list[GRACECollectionSH],
    coeff_list: list[str] = ...,
    verbose: bool = ...,
) -> list[GRACECollectionSH]: ...
def replace_low_degrees(
    grace_collection_sh: GRACECollectionSH | list[GRACECollectionSH],
    coeff_list: list[str] | None = None,
    verbose: bool = True,
) -> GRACECollectionSH | list[GRACECollectionSH]:
    """Replace low-degree spherical-harmonic coefficients with Technical Note values.

    The relevant Technical Note files are downloaded to the cache if missing or
    outdated (URLs from ``TN_13_TN_14.ini``): degree-1 terms come from TN-13 and
    ``C2,0`` / ``C3,0`` from TN-14. When the collection mixes centres, or the
    collection centre has no dedicated Technical Note series, the mean over the
    available centres is used. Only dates common to the collection and the
    Technical Note are replaced; the data are truncated at the last common
    date. Processing steps recording the substitutions are appended.

    Parameters
    ----------
    grace_collection_sh : GRACECollectionSH or list of GRACECollectionSH
        Spherical-harmonic collection(s) to modify. A list is processed
        element-wise.
    coeff_list : list of str or None, optional
        Coefficients to replace, each given as ``"<C|S><degree>,<order>"``
        (e.g. ``"C2,0"``). Defaults to
        ``["C1,0", "C1,1", "S1,1", "C2,0", "C3,0"]`` when ``None``.
    verbose : bool, optional
        If ``True``, print a summary of the replaced dates (and the unavailable
        ones). Default is ``True``.

    Returns
    -------
    GRACECollectionSH or list of GRACECollectionSH
        The collection(s) with substituted low-degree coefficients (same
        container type as the input).
    """
    if coeff_list is None:
        coeff_list = ["C1,0", "C1,1", "S1,1", "C2,0", "C3,0"]
    if isinstance(grace_collection_sh, list):
        return [
            replace_low_degrees(
                grace_collection, coeff_list=coeff_list, verbose=verbose
            )
            for grace_collection in grace_collection_sh
        ]

    else:
        grace_collection_sh_replaced = grace_collection_sh.copy()
        dates_grace = grace_collection_sh_replaced.data.index.get_level_values("date")
        date_grace_max = max(dates_grace)

        tn_corrections = read_solutions_ini(tn_correction_url_file)

        tn_corrections_dict = {}
        for tn_correction in tn_corrections:
            tn_filename = os.path.basename(tn_corrections[tn_correction]["url"])
            tn_number = tn_filename.split("_")[0]

            if "CSR" in tn_filename.upper():
                tn_centre = "CSR"
            elif "GFZ" in tn_filename.upper():
                tn_centre = "GFZ"
            elif "GSFC" in tn_filename.upper():
                tn_centre = "GSFC"
            elif "JPL" in tn_filename.upper():
                tn_centre = "JPL"
            else:
                tn_centre = ""
                print("Unknown centre")

            if tn_filename not in os.listdir(cache_dir):
                # Download the file if it is not in the cache
                print("Data not found in cache.")
                try:
                    download_data(tn_corrections[tn_correction], cache_dir)
                except URLError:
                    print(
                        f"Error: {tn_filename} not found or unacessible on the server."
                    )
                    continue

            tn_data = read_low_degrees(os.path.join(cache_dir, tn_filename))

            if tn_data.index.get_level_values("date").max() < date_grace_max:
                # Download the file if it is not up to date compare to GRACECollectionSH used
                try:
                    download_data(tn_corrections[tn_correction], cache_dir)
                except URLError:
                    print(
                        f"Error: {tn_filename} not found or unacessible on the server."
                    )
                    continue
                tn_data = read_low_degrees(os.path.join(cache_dir, tn_filename))

            if tn_number not in tn_corrections_dict:
                tn_corrections_dict[tn_number] = {}
            tn_corrections_dict[tn_number][tn_centre] = tn_data

        for tn_number in tn_corrections_dict:
            tn_corrections_dict[tn_number]["MEAN"] = (
                pda.concat(
                    [
                        tn_corrections_dict[tn_number][tn_centre]
                        for tn_centre in tn_corrections_dict[tn_number]
                    ]
                )
                .groupby(["date", "degree", "order"])
                .mean()
            )

        processing_dict = {}
        data_grace = grace_collection_sh_replaced.data
        for coeff in coeff_list:
            (coef, degree, order) = re.match(r"([CS])(\d),(\d)", coeff).groups()
            degree = int(degree)
            order = int(order)
            if degree == 1 and (
                (coef == "C" and order in [0, 1]) or (coef == "S" and order == 1)
            ):
                tn_number = "TN-13"
            elif degree in [2, 3] and order == 0 and coef == "C":
                tn_number = "TN-14"
            else:
                tn_number = None
                print(f"No data available for coefficient {coeff:}.")
                continue

            if tn_number is not None:
                if len(grace_collection_sh_replaced.centers) == 1:
                    tn_centre = (
                        grace_collection_sh_replaced.centers[0]
                        if grace_collection_sh_replaced.centers[0]
                        in tn_corrections_dict[tn_number]
                        else "MEAN"
                    )
                else:
                    tn_centre = "MEAN"

                tn_data = (
                    tn_corrections_dict[tn_number][tn_centre]
                    .loc[:, degree, order]
                    .loc[:, [coef, f"sigma_{coef}"]]
                    .dropna()
                )
                tn_dates = tn_data.index.get_level_values("date").unique()

                dates_grace = data_grace.index.get_level_values("date").unique()

                if (
                    degree not in data_grace.index.get_level_values("degree").unique()
                    or order
                    not in data_grace.loc[:, degree, :]
                    .index.get_level_values("order")
                    .unique()
                ):
                    add_degree_order_pda = (
                        pda.DataFrame(
                            {
                                "date": dates_grace,
                                "degree": degree,
                                "order": order,
                                "C": 0,
                                "S": 0,
                                "sigma_C": 0,
                                "sigma_S": 0,
                            }
                        )
                        .set_index(["date", "degree", "order"])
                        .sort_index()
                    )
                    data_grace = pda.concat(
                        [data_grace, add_degree_order_pda]
                    ).sort_index()

                dates_common = list(sorted(list(set(dates_grace) & set(tn_dates))))
                dates_unavailable = list(
                    sorted(list(set(dates_grace) - set(dates_common)))
                )
                index = pda.MultiIndex.from_product(
                    [dates_common, [degree], [order]], names=["date", "degree", "order"]
                )
                data_grace.loc[(index), coef] = tn_data.loc[dates_common, coef].values
                data_grace.loc[(index), f"sigma_{coef}"] = tn_data.loc[
                    dates_common, f"sigma_{coef}"
                ].values
                data_grace = data_grace.loc[: max(dates_common)]

                if f"{tn_number:} {tn_centre:}" not in processing_dict:
                    processing_dict[f"{tn_number:} {tn_centre:}"] = [coeff]
                else:
                    processing_dict[f"{tn_number:} {tn_centre:}"] += [coeff]

                if verbose:
                    print(
                        f"Replacing {coeff:} of {', '.join(grace_collection_sh_replaced.releases):} with {tn_number:} from {tn_centre:} for dates : {dates_common[0]:} to {dates_common[-1]:} ({len(dates_common) / len(dates_grace) * 100:.01f}%)"
                    )
                    if len(dates_unavailable) > 0:
                        print(
                            f"\tUnavailable dates : {list_date2periods_str(dates_unavailable)}"
                        )

        grace_collection_sh_replaced.data = data_grace
        for tn_corr in processing_dict:
            grace_collection_sh_replaced.processing += [
                f"{', '.join(processing_dict[tn_corr]):} replaced with {tn_corr:}"
            ]
        grace_collection_sh_replaced.update()

        return grace_collection_sh_replaced


def read_low_degrees(filename) -> pda.DataFrame:
    """Read a TN-13 or TN-14 Technical Note file of low-degree coefficients.

    The file type is inferred from ``"TN-13"`` or ``"TN-14"`` in ``filename``.
    Start/end dates in the file are collapsed to a mid-month date. For TN-14,
    the ``C2,0`` and ``C3,0`` uncertainties are unscaled by ``1e-10`` and the
    ``S`` columns are set to zero.

    Parameters
    ----------
    filename : str
        Path to the Technical Note file. Must contain ``"TN-13"`` or
        ``"TN-14"`` in its name.

    Returns
    -------
    pandas.DataFrame
        Frame indexed by ``("date", "degree", "order")`` with columns ``C``,
        ``S``, ``sigma_C`` and ``sigma_S``.

    Raises
    ------
    ValueError
        If ``filename`` matches neither ``"TN-13"`` nor ``"TN-14"``.
    """
    if "TN-13" in filename:
        with open(filename) as file:
            lines = file.readlines()
        i = 0
        while not lines[i].startswith("GRCOF2"):
            i += 1
        skiprows = i
        data = pda.read_csv(
            filename,
            skiprows=skiprows,
            sep=r"\s+",
            header=None,
            names=[
                "degree",
                "order",
                "C",
                "S",
                "sigma_C",
                "sigma_S",
                "date_start",
                "date_end",
            ],
            usecols=[1, 2, 3, 4, 5, 6, 7, 8],
        )

        data["date_start"] = list(map(date_yyyymmdd2datetime, data["date_start"]))
        data["date_end"] = list(map(date_yyyymmdd2datetime, data["date_end"]))
        data["date"] = list(
            map(date_middle_month, data["date_start"], data["date_end"])
        )

        data = (
            data.drop(columns=["date_start", "date_end"])
            .set_index(["date", "degree", "order"])
            .sort_index()
        )

    elif "TN-14" in filename:
        with open(filename) as file:
            lines = file.readlines()
        i = 0
        while not lines[i].startswith("Product:"):
            i += 1
        skiprows = i + 1

        data = pda.read_csv(
            filename,
            skiprows=skiprows,
            sep=r"\s+",
            header=None,
            names=[
                "date_start",
                "C2,0",
                "sigma_C2,0",
                "C3,0",
                "sigma_C3,0",
                "date_end",
            ],
            usecols=[1, 2, 4, 5, 7, 9],
        )

        data["date_start"] = list(map(date_decimal_year2datetime, data["date_start"]))
        data["date_end"] = list(map(date_decimal_year2datetime, data["date_end"]))
        data["date"] = list(
            map(date_middle_month, data["date_start"], data["date_end"])
        )

        data = (
            data.drop(columns=["date_start", "date_end"]).set_index("date").sort_index()
        )
        data["order"] = 0

        data_c20 = data[["C2,0", "sigma_C2,0", "order"]].copy()
        data_c20["degree"] = 2
        data_c20 = data_c20.rename(columns={"C2,0": "C", "sigma_C2,0": "sigma_C"})
        data_c30 = data[["C3,0", "sigma_C3,0", "order"]].copy()
        data_c30["degree"] = 3
        data_c30 = data_c30.rename(columns={"C3,0": "C", "sigma_C3,0": "sigma_C"})

        data = (
            pda.concat([data_c20, data_c30])
            .reset_index()
            .set_index(["date", "degree", "order"])
            .sort_index()
        )
        data["sigma_C"] *= 1e-10  # C20 and C30 sigma are scaled by 1e10
        data["S"] = 0
        data["sigma_S"] = 0
        data = data[["C", "S", "sigma_C", "sigma_S"]]
    else:
        raise ValueError(f"Unknown TN file: {os.path.basename(filename)}.")

    return data
