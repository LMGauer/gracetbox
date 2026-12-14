"""Shared pytest fixtures for the gracetbox test suite.

The helpers here centralise the two things almost every test needs: a path to
the bundled real GRACE-FO data directory, and factories that build small
synthetic spherical-harmonic tables / collections without touching any file on
disk.
"""

import datetime
import os

import numpy as np
import pandas as pd
import pytest

from gracetbox import GRACECollectionSH

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
GRACEFO_CSR_DIR = os.path.join(DATA_DIR, "GRACE-FO CSR RL06.2")


@pytest.fixture(scope="session")
def data_dir() -> str:
    """Absolute path to the ``tests/data`` directory."""
    return DATA_DIR


@pytest.fixture(scope="session")
def gracefo_csr_dir() -> str:
    """Absolute path to the bundled GRACE-FO CSR RL06.2 solution directory."""
    return GRACEFO_CSR_DIR


@pytest.fixture(scope="session")
def gracefo_csr_collection(gracefo_csr_dir: str) -> GRACECollectionSH:
    """A :class:`GRACECollectionSH` loaded once from the bundled CSR RL06.2 files.

    Session-scoped: parsing the ~66 real solution files is done a single time
    for the whole test run. Tests that mutate the collection must call
    ``.copy()`` first.
    """
    collection = GRACECollectionSH()
    collection.from_grace_sh_files(gracefo_csr_dir)
    return collection


@pytest.fixture
def monthly_dates():
    """Factory returning a list of mid-month :class:`datetime.date` objects.

    ``monthly_dates(n, start=datetime.date(2005, 1, 15))`` yields ``n`` dates
    spaced one month apart (a fixed 30-day step, which is enough for the
    least-squares model tests).
    """

    def _make(
        n: int, start: datetime.date = datetime.date(2005, 1, 15)
    ) -> list[datetime.date]:
        return [start + datetime.timedelta(days=30 * i) for i in range(n)]

    return _make


@pytest.fixture
def make_sh_coeffs():
    """Factory for a synthetic SH coefficient table indexed by ``(degree, order)``.

    ``make_sh_coeffs(lmax=4, seed=0, scale=1e-2)`` returns a
    :class:`pandas.DataFrame` with columns ``C``, ``S``, ``sigma_C`` and
    ``sigma_S``. Sine terms of order 0 are forced to zero, matching the
    convention used throughout the toolbox.
    """

    def _make(lmax: int = 4, seed: int = 0, scale: float = 1e-2) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        tuples = [
            (degree, order) for degree in range(lmax + 1) for order in range(degree + 1)
        ]
        index = pd.MultiIndex.from_tuples(tuples, names=["degree", "order"])
        n = len(index)
        frame = pd.DataFrame(
            {
                "C": rng.normal(scale=scale, size=n),
                "S": rng.normal(scale=scale, size=n),
                "sigma_C": rng.uniform(scale * 1e-2, scale * 1e-1, size=n),
                "sigma_S": rng.uniform(scale * 1e-2, scale * 1e-1, size=n),
            },
            index=index,
        )
        frame.loc[(slice(None), 0), "S"] = 0.0
        return frame

    return _make


@pytest.fixture
def make_sh_dataframe():
    """Factory for a synthetic SH table indexed by ``(date, degree, order)``.

    ``make_sh_dataframe(dates=None, lmax=2, seed=0)`` returns a
    :class:`pandas.DataFrame` with columns ``C``, ``S``, ``sigma_C`` and
    ``sigma_S``. When ``dates`` is ``None`` a single 2020-01-15 epoch is used.
    """

    def _make(
        dates: list[datetime.date] | None = None,
        lmax: int = 2,
        seed: int = 0,
    ) -> pd.DataFrame:
        if dates is None:
            dates = [datetime.date(2020, 1, 15)]
        rng = np.random.default_rng(seed)
        tuples = [
            (date, degree, order)
            for date in dates
            for degree in range(lmax + 1)
            for order in range(degree + 1)
        ]
        index = pd.MultiIndex.from_tuples(tuples, names=["date", "degree", "order"])
        n = len(index)
        frame = pd.DataFrame(
            {
                "C": rng.normal(size=n),
                "S": rng.normal(size=n),
                "sigma_C": rng.uniform(0.01, 0.1, size=n),
                "sigma_S": rng.uniform(0.01, 0.1, size=n),
            },
            index=index,
        )
        frame.loc[(slice(None), slice(None), 0), "S"] = 0.0
        return frame

    return _make


@pytest.fixture
def make_sh_collection(make_sh_dataframe):
    """Factory wrapping a synthetic SH table into a :class:`GRACECollectionSH`.

    ``make_sh_collection(data=None, **kwargs)`` either wraps a supplied table or
    builds one via :func:`make_sh_dataframe` with ``kwargs``. The metadata
    fields required by :meth:`GRACECollectionSH.update` are filled with
    placeholder ``"TEST"`` values.
    """

    def _make(data: pd.DataFrame | None = None, **kwargs) -> GRACECollectionSH:
        if data is None:
            data = make_sh_dataframe(**kwargs)
        degrees = data.index.get_level_values("degree")
        collection = GRACECollectionSH()
        collection.data = data
        collection.releases = ["TEST"]
        collection.centers = ["TEST"]
        collection.missions = ["TEST"]
        collection.lmin = int(degrees.min())
        collection.lmax = int(degrees.max())
        collection.update()
        return collection

    return _make
