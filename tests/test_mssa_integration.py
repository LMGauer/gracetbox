import datetime

import numpy as np
import xarray as xr

from gracetbox import GRACECollectionGrid
from gracetbox.processing.filter import apply_mssa_filter
from gracetbox.processing.interp import interp_mssa, interpolation_sin


class _SequentialPool:
    def __init__(self, *_args, **_kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def imap_unordered(self, func, iterable):
        for item in iterable:
            yield func(item)


class _SequentialContext:
    Pool = _SequentialPool


def _monthly_dates_2003() -> list[datetime.date]:
    return [datetime.date(2003, month, 15) for month in range(1, 13)]


def _build_grid(
    name: str,
    dates: list[datetime.date],
    phase: float = 0.0,
    missing_dates: list[datetime.date] | None = None,
) -> GRACECollectionGrid:
    lat = np.array([30.0, 10.0], dtype=np.float64)
    lon = np.array([-20.0, 0.0, 20.0, 40.0], dtype=np.float64)
    time = np.arange(len(dates), dtype=np.float64)

    ewh = np.empty((len(dates), len(lat), len(lon)), dtype=np.float64)
    for tidx, tval in enumerate(time):
        for ilat, lat_val in enumerate(lat):
            for ilon, lon_val in enumerate(lon):
                ewh[tidx, ilat, ilon] = (
                    0.3 * np.sin(2.0 * np.pi * (tval / 12.0 + phase))
                    + 0.15 * np.cos(2.0 * np.pi * (tval / 6.0 + phase / 2.0))
                    + 0.01 * lat_val
                    - 0.001 * lon_val
                )

    sigma = np.full_like(ewh, 0.05)

    grid = GRACECollectionGrid()
    grid.name = name
    grid.type = "GSM"
    grid.format = "Grid"
    grid.unit = "Equivalent Water Height [cm]"
    grid.centers = [name]
    grid.releases = [f"{name} RLTEST"]
    grid.missions = ["GRACE-FO"]
    grid.data = xr.Dataset(
        {
            "ewh": (("date", "lat", "lon"), ewh),
            "sigma_ewh": (("date", "lat", "lon"), sigma),
        },
        coords={"date": dates, "lat": lat, "lon": lon},
    )
    grid.missing_date = list(missing_dates or [])
    grid.interpolated_date = []
    grid.update()
    return grid


def test_interp_mssa_fills_missing_months_on_synthetic_grids(monkeypatch) -> None:
    """Check that interp_mssa fills the missing months of synthetic grids and records the interpolation on every returned stage."""
    monkeypatch.setattr(
        interpolation_sin, "multiprocessing_context", lambda: _SequentialContext
    )

    all_dates = _monthly_dates_2003()
    missing_dates = [datetime.date(2003, 3, 15), datetime.date(2003, 7, 15)]
    provided_dates = [date for date in all_dates if date not in missing_dates]

    grid_a = _build_grid(
        "TESTA", provided_dates, phase=0.0, missing_dates=missing_dates
    )
    grid_b = _build_grid(
        "TESTB", provided_dates, phase=0.08, missing_dates=missing_dates
    )

    interp_sin_out, sigma_filtered_out, interp_mssa_out = interp_mssa(
        [grid_a, grid_b],
        window_size=4,
        n_components=2,
        n_sigma=None,
        mssa_backend="numpy",
    )

    assert len(interp_sin_out) == 2
    assert len(sigma_filtered_out) == 2
    assert len(interp_mssa_out) == 2

    for collection in interp_sin_out:
        assert collection.interpolated_date == missing_dates
        assert collection.data.sizes["date"] == 12
        assert not np.isnan(collection.data["ewh"].values).any()
        assert "Interpolated missing data (Poly 3 + 2 Sin)" in collection.processing

    for collection in sigma_filtered_out:
        assert collection.data.sizes["date"] == 12
        assert not np.isnan(collection.data["sigma_ewh"].values).any()

    for collection in interp_mssa_out:
        assert collection.interpolated_date == missing_dates
        assert collection.data.sizes["date"] == 12
        assert not np.isnan(collection.data["ewh"].values).any()
        assert any(
            "Interpolated using M-SSA" in str(step) for step in collection.processing
        )


def test_apply_mssa_filter_returns_expected_shapes_on_synthetic_grid() -> None:
    """Check the output shapes of apply_mssa_filter with return_components=True on a single synthetic grid."""
    grid = _build_grid("FILTER", _monthly_dates_2003(), phase=0.03)

    filtered_grid, reconstructed_components, singular_values = apply_mssa_filter(
        grid,
        window_size=4,
        n_components=2,
        n_neigh=1,
        dist_neigh=1,
        return_components=True,
        mssa_backend="numpy",
    )

    assert isinstance(filtered_grid, GRACECollectionGrid)
    assert filtered_grid.data["ewh"].shape == (12, 2, 4)
    assert filtered_grid.data["sigma_ewh"].shape == (12, 2, 4)
    assert reconstructed_components.shape == (12, 2, 4, 2)
    assert singular_values.shape == (2, 4, 2)
    assert not np.isnan(filtered_grid.data["ewh"].values).any()
    assert any("MSSA Filter" in str(step) for step in filtered_grid.processing)


def test_apply_mssa_filter_list_api_without_components() -> None:
    """Check that apply_mssa_filter returns a list of filtered grids when given a list and return_components=False."""
    grids = [
        _build_grid("FILTERA", _monthly_dates_2003(), phase=0.01),
        _build_grid("FILTERB", _monthly_dates_2003(), phase=0.05),
    ]

    filtered = apply_mssa_filter(
        grids,
        window_size=4,
        n_components=2,
        n_neigh=1,
        dist_neigh=1,
        return_components=False,
        mssa_backend="numpy",
    )

    assert isinstance(filtered, list)
    assert len(filtered) == 2
    for collection in filtered:
        assert collection.data["ewh"].shape == (12, 2, 4)
        assert np.isfinite(collection.data["ewh"].values).all()
        assert any("MSSA Filter" in str(step) for step in collection.processing)
