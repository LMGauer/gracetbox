"""Removal of monthly solutions with too few days of data.

Reads the list of days not used in each monthly solution and drops the
solutions above a given threshold.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import overload

import pandas as pda

from ... import GRACECollection, GRACECollectionGrid, GRACECollectionSH
from ...config import cache_dir
from ...utils import download_data, read_solutions_ini

here_dir = os.path.dirname(os.path.abspath(__file__))
dates_unused_url_file = os.path.join(here_dir, "dates_unused.ini")


def _convert_period_to_days(period: str) -> int:

    if isinstance(period, float):
        return 0

    elif isinstance(period, str):
        list_days = period.split(",")

        total_days = 0
        for list_day in list_days:
            if "days used" in list_day:
                continue
            elif "No Coverage" in list_day:
                total_days += 30
            elif "GRACE-FO begins coverage" in list_day:
                continue
            elif "-" in list_day:
                start_day, end_day = list_day.split("-")
                start_day = int(start_day)
                end_day = int(end_day)
                total_days += end_day - start_day + 1
            elif "to" in list_day:
                start_day, end_day = list_day.split("to")
                start_day = int(start_day)
                end_day = int(end_day)
                total_days += end_day - start_day + 1
            else:
                try:
                    list_day = int(list_day)
                    total_days += 1
                except ValueError:
                    print(f"Error: {list_day} is not a valid day. Value ignored.")
        return total_days
    else:
        print(f"Error: {period} is not a float or a string")
        return 0


def read_unused_dates() -> pda.DataFrame:
    """Read the per-month count of unused days from the PO.DAAC listing.

    The source file is downloaded to the cache when missing or older than 12
    hours (URL from ``dates_unused.ini``). For each month it reports the number
    of missing/unused days, both common to all centres and per centre.

    Returns
    -------
    pandas.DataFrame
        Frame indexed by ``date`` (the 15th of each month) with columns
        ``ALL``, ``CSR``, ``GFZ`` and ``JPL`` giving the number of unused days.

    Raises
    ------
    FileNotFoundError
        If the source file cannot be found in the cache after the download
        attempt.
    """
    dates_unused_url = read_solutions_ini(dates_unused_url_file)
    dates_unused_url = dates_unused_url[list(dates_unused_url.keys())[0]]

    dates_unused_filename = os.path.basename(dates_unused_url["url"])

    if (
        dates_unused_filename not in os.listdir(cache_dir)
        or os.path.getmtime(os.path.join(cache_dir, dates_unused_filename))
        < datetime.now().timestamp() - 3600 * 12
    ):
        download_data(dates_unused_url, cache_dir)

    if dates_unused_filename in os.listdir(cache_dir):
        dates_unused = pda.read_csv(os.path.join(cache_dir, dates_unused_filename))
        dates_unused = dates_unused.rename(
            columns={col: col.strip() for col in dates_unused.columns}
        )  # Handle error insertion in the csv file downloaded from podaac drive

        dates_unused_formated = []
        for _i, row in dates_unused.iterrows():
            date = datetime(
                year=int(row["YEAR"]),
                month=datetime.strptime(row["MONTH"], "%b").month,
                day=15,
            )

            miss_all = _convert_period_to_days(row["COMMON MISSING DAYS"])
            miss_csr = _convert_period_to_days(row["CSR unused days"]) + miss_all
            miss_gfz = _convert_period_to_days(row["GFZ unused days"]) + miss_all
            miss_jpl = _convert_period_to_days(row["JPL unused days"]) + miss_all

            dates_unused_formated.append([date, miss_all, miss_csr, miss_gfz, miss_jpl])

        dates_unused_formated = (
            pda.DataFrame(
                dates_unused_formated, columns=["date", "ALL", "CSR", "GFZ", "JPL"]
            )
            .groupby(["date"])
            .max()
        )

        dates_unused_formated.loc["2015-01-15"] = 31
        dates_unused_formated.loc["2015-02-15"] = 31

        return dates_unused_formated

    else:
        raise FileNotFoundError(
            f"Error: {dates_unused_filename} not found in {cache_dir}"
        )


@overload
def filter_by_unused_dates(
    grace_collection: GRACECollectionSH, max_unused_days: int
) -> GRACECollectionSH: ...
@overload
def filter_by_unused_dates(
    grace_collection: list[GRACECollectionSH], max_unused_days: int
) -> list[GRACECollectionSH]: ...
@overload
def filter_by_unused_dates(
    grace_collection: GRACECollectionGrid, max_unused_days: int
) -> GRACECollectionGrid: ...
@overload
def filter_by_unused_dates(
    grace_collection: list[GRACECollectionGrid], max_unused_days: int
) -> list[GRACECollectionGrid]: ...
def filter_by_unused_dates(
    grace_collection: GRACECollectionSH
    | list[GRACECollectionSH]
    | GRACECollectionGrid
    | list[GRACECollectionGrid],
    max_unused_days: int = 15,
) -> (
    GRACECollectionSH
    | list[GRACECollectionSH]
    | GRACECollectionGrid
    | list[GRACECollectionGrid]
):
    """Drop the dates of a collection that have too many unused days.

    Dates whose unused-day count (see :func:`read_unused_dates`) exceeds
    ``max_unused_days`` are removed from the collection. When the collection
    centres match dedicated columns of the unused-days table, the maximum over
    those centres is used; otherwise the common ``ALL`` count is used. A
    processing step is appended and the collection is updated in place on the
    returned copy.

    Parameters
    ----------
    grace_collection : GRACECollectionSH or GRACECollectionGrid or list of these
        Collection(s) to filter. A list is processed element-wise.
    max_unused_days : int, optional
        Maximum number of unused days a date may have to be kept. Default is
        ``15``.

    Returns
    -------
    GRACECollectionSH or GRACECollectionGrid or list of these
        The date-filtered collection(s) (same container type as the input).

    Raises
    ------
    TypeError
        If a non-list argument is neither a spherical-harmonic nor a gridded
        collection.
    """
    if isinstance(grace_collection, list):
        return [
            filter_by_unused_dates(grace_collection_i, max_unused_days=max_unused_days)
            for grace_collection_i in grace_collection
        ]  # type: ignore

    elif isinstance(grace_collection, GRACECollection):
        grace_collection_filtered = grace_collection.copy()
        dates_unused = read_unused_dates()

        centers = grace_collection_filtered.centers
        if not isinstance(centers, list):
            centers = [centers]
        matching_centers = [
            center for center in centers if center in dates_unused.columns.values
        ]

        if matching_centers:
            unused_days = dates_unused[matching_centers].max(axis=1)
        else:
            unused_days = dates_unused["ALL"]

        unused_days = list(
            map(
                pda.to_datetime, unused_days[unused_days > max_unused_days].index.values
            )
        )

        if isinstance(grace_collection_filtered, GRACECollectionGrid):
            dates_index = list(
                map(
                    lambda x: pda.to_datetime(x) not in unused_days,
                    grace_collection_filtered.data.date.values,
                )
            )

            grace_collection_filtered.data = grace_collection_filtered.data[dates_index]

        elif isinstance(grace_collection_filtered, GRACECollectionSH):
            dates_index = list(
                filter(
                    lambda x: pda.to_datetime(x) not in unused_days,
                    list(
                        sorted(
                            grace_collection_filtered.data.index.get_level_values(
                                "date"
                            )
                            .unique()
                            .tolist()
                        )
                    ),
                )
            )

            grace_collection_filtered.data = grace_collection_filtered.data.loc[
                dates_index
            ]

        else:
            raise TypeError(
                f"None of the GRACE collection type is recognized for {grace_collection} with type {type(grace_collection)}"
            )

        grace_collection_filtered.processing.append(
            f"Filter date with more than {max_unused_days} unused days"
        )
        grace_collection_filtered.update()

        return grace_collection_filtered
