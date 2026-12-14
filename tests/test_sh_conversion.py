"""Tests for :mod:`gracetbox.sh.conversion`.

Coverage focuses on the invariants that do not depend on the (lenapy vs
pyshtools) backend actually in use: the geopotential <-> EWH scaling is an exact
analytic inverse, and a band-limited field survives a synthesis/analysis
round-trip up to the truncation error of the grid.
"""

import numpy as np
import pytest
import xarray as xr

from gracetbox.sh import (
    ewh_grid2ewh_sh,
    ewh_sh2ewh_grid,
    ewh_sh2geopotential_sh,
    geopotential_sh2ewh_grid,
    geopotential_sh2ewh_sh,
)
from gracetbox.sh.conversion import validate_grid_uncertainty_method

# Degree 0 load Love number k_0 is exactly -1 in the bundled file, so the
# geopotential <-> EWH scaling factor (proportional to 1 / (1 + k_l)) is
# singular there. Every scaling test below therefore starts at degree 1.
_LMAX = 5


def _scaling_factor(degree: int, klove: np.ndarray) -> float:
    ae, rhoe, rhow = 6371000.0, 5514.0, 1000.0
    return rhoe * ae * (2 * degree + 1) / (3 * rhow * (1 + klove[degree])) * 1e2


def test_geopotential_ewh_scaling_is_exact_inverse(make_sh_coeffs) -> None:
    """``ewh_sh2geopotential_sh`` undoes ``geopotential_sh2ewh_sh`` coefficient-wise."""
    coeffs = make_sh_coeffs(lmax=_LMAX).loc[1:]

    ewh = geopotential_sh2ewh_sh(coeffs)
    recovered = ewh_sh2geopotential_sh(ewh)

    np.testing.assert_allclose(recovered["C"], coeffs["C"], rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(recovered["S"], coeffs["S"], rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(
        recovered["sigma_C"], coeffs["sigma_C"], rtol=1e-12, atol=1e-18
    )


def test_geopotential_sh2ewh_sh_applies_degree_dependent_factor(make_sh_coeffs) -> None:
    """Each coefficient is scaled by the isotropic factor, sigmas by its absolute value."""
    from gracetbox.config import _Love_number_file

    klove = np.loadtxt(_Love_number_file, usecols=range(1, 4), unpack=True)[2]

    coeffs = make_sh_coeffs(lmax=_LMAX).loc[1:]
    ewh = geopotential_sh2ewh_sh(coeffs)

    for degree in range(1, _LMAX + 1):
        factor = _scaling_factor(degree, klove)
        np.testing.assert_allclose(
            ewh.loc[degree, "C"], coeffs.loc[degree, "C"] * factor, rtol=1e-12
        )
        np.testing.assert_allclose(
            ewh.loc[degree, "sigma_S"],
            coeffs.loc[degree, "sigma_S"] * abs(factor),
            rtol=1e-12,
        )


def test_ewh_sh2ewh_grid_dataset_structure(make_sh_coeffs) -> None:
    """The synthesised dataset carries ``ewh`` / ``sigma_ewh`` on a sorted lat/lon grid."""
    grid = ewh_sh2ewh_grid(make_sh_coeffs(lmax=_LMAX), interval=6.0, method="none")

    assert isinstance(grid, xr.Dataset)
    assert set(grid.data_vars) == {"ewh", "sigma_ewh"}
    assert grid["ewh"].dims == ("lat", "lon")
    assert grid["ewh"].shape == (30, 60)
    assert grid["sigma_ewh"].shape == grid["ewh"].shape
    # latitude decreasing north -> south, longitude increasing west -> east
    assert np.all(np.diff(grid["lat"].values) < 0)
    assert np.all(np.diff(grid["lon"].values) > 0)


def test_ewh_sh2ewh_grid_method_none_gives_zero_uncertainty(make_sh_coeffs) -> None:
    """``method="none"`` disables uncertainty propagation and zeroes ``sigma_ewh``."""
    grid = ewh_sh2ewh_grid(make_sh_coeffs(lmax=_LMAX), interval=6.0, method="none")

    assert np.all(grid["sigma_ewh"].values == 0.0)
    assert np.any(grid["ewh"].values != 0.0)


def test_ewh_sh_grid_roundtrip_recovers_band_limited_field(make_sh_coeffs) -> None:
    """Synthesis then analysis returns the input coefficients within the grid truncation error."""
    coeffs = make_sh_coeffs(lmax=_LMAX)

    grid = ewh_sh2ewh_grid(coeffs, interval=6.0, method="none")
    recovered = ewh_grid2ewh_sh(grid)

    joined = coeffs.join(recovered, lsuffix="_in", rsuffix="_out", how="inner")
    in_band = joined[joined.index.get_level_values("degree") >= 1]

    np.testing.assert_allclose(in_band["C_out"], in_band["C_in"], rtol=5e-3, atol=2e-4)
    np.testing.assert_allclose(in_band["S_out"], in_band["S_in"], rtol=5e-3, atol=2e-4)


def test_geopotential_sh2ewh_grid_matches_two_step_chain(make_sh_coeffs) -> None:
    """The convenience wrapper equals ``ewh_sh2ewh_grid(geopotential_sh2ewh_sh(...))``."""
    coeffs = make_sh_coeffs(lmax=_LMAX).loc[1:]

    direct = geopotential_sh2ewh_grid(coeffs, method="none")
    chained = ewh_sh2ewh_grid(geopotential_sh2ewh_sh(coeffs), method="none")

    xr.testing.assert_allclose(direct, chained)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("analytic", "analytic"),
        ("  MC  ", "mc"),
        ("Approx", "approx"),
        ("NONE", "none"),
    ],
)
def test_validate_grid_uncertainty_method_normalises(raw: str, expected: str) -> None:
    """Case and surrounding whitespace are ignored when validating the method name."""
    assert validate_grid_uncertainty_method(raw) == expected


def test_validate_grid_uncertainty_method_rejects_unknown() -> None:
    """An unsupported method name raises :class:`ValueError`."""
    with pytest.raises(ValueError, match="Unsupported grid uncertainty method"):
        validate_grid_uncertainty_method("bootstrap")
