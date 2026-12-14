"""Tests for :mod:`gracetbox.analysis.modeling`.

The least-squares model fitters are exercised against noiseless synthetic
series built from known parameters, so the recovered ``offset`` / ``trend`` /
amplitudes must match to numerical precision. A parametrised smoke test keeps
every public model function honest about its return contract.
"""

import numpy as np
import pytest

from gracetbox.analysis import (
    ac_as2a_phi,
    model_poly1,
    model_poly1_n_1sin,
    model_poly1_n_2sins,
    model_poly2,
    model_poly2_n_1sin,
    model_poly2_n_2sins,
    model_poly3_n_2sins,
)
from gracetbox.utils import date_datetime2decimal_year

ALL_MODELS = [
    model_poly1,
    model_poly2,
    model_poly1_n_1sin,
    model_poly1_n_2sins,
    model_poly2_n_1sin,
    model_poly2_n_2sins,
    model_poly3_n_2sins,
]


# --------------------------------------------------------------------------- #
# ac_as2a_phi
# --------------------------------------------------------------------------- #
def test_ac_as2a_phi_amplitude_and_phase() -> None:
    """``(a_c, a_s)`` maps to ``(hypot, atan2)`` with first-order sigma propagation."""
    a, phi, s_a, s_phi = ac_as2a_phi(3.0, 4.0, s_ac=0.1, s_as=0.1)

    assert a == pytest.approx(5.0)
    assert phi == pytest.approx(np.arctan2(4.0, 3.0))
    # s_a = sqrt((a_c/a)^2 s_ac^2 + (a_s/a)^2 s_as^2) with equal sigmas -> 0.1
    assert s_a == pytest.approx(0.1)
    assert s_phi == pytest.approx(np.hypot(3.0 * 0.1, 4.0 * 0.1) / 5.0**2)


def test_ac_as2a_phi_wraps_phase_into_2pi() -> None:
    """A negative ``a_s`` yields a phase in ``[0, 2 * pi)``, not a negative angle."""
    _, phi, _, _ = ac_as2a_phi(1.0, -1.0)

    assert 0.0 <= phi < 2.0 * np.pi
    assert phi == pytest.approx(7.0 * np.pi / 4.0)


def test_ac_as2a_phi_zero_amplitude_leaves_phase_undefined() -> None:
    """At zero amplitude ``s_a`` collapses to 0 and ``s_phi`` is ``nan``."""
    a, _, s_a, s_phi = ac_as2a_phi(0.0, 0.0, s_ac=0.2, s_as=0.2)

    assert a == 0.0
    assert s_a == 0.0
    assert np.isnan(s_phi)


# --------------------------------------------------------------------------- #
# polynomial / sinusoid fitters
# --------------------------------------------------------------------------- #
def test_model_poly1_recovers_offset_and_trend(monthly_dates) -> None:
    """A pure offset + linear trend is recovered exactly, and the model callable reproduces it."""
    dates = monthly_dates(72)
    years = np.asarray(date_datetime2decimal_year(dates))
    year_ref = int(years.mean())
    truth = 12.0 - 3.5 * (years - year_ref)

    model, predict = model_poly1(truth, years)

    assert model["offset"] == pytest.approx(12.0)
    assert model["trend"] == pytest.approx(-3.5)
    assert model["s_offset"] > 0.0
    np.testing.assert_allclose(predict(years), truth, rtol=1e-9, atol=1e-9)


def test_model_poly2_recovers_acceleration(monthly_dates) -> None:
    """The quadratic term is identified alongside offset and trend."""
    dates = monthly_dates(96)
    years = np.asarray(date_datetime2decimal_year(dates))
    year_ref = int(years.mean())
    dt = years - year_ref
    truth = 1.0 + 2.0 * dt + 0.5 * dt**2

    model, _ = model_poly2(truth, years)

    assert model["offset"] == pytest.approx(1.0)
    assert model["trend"] == pytest.approx(2.0)
    assert model["acceleration"] == pytest.approx(0.5)


def test_model_poly1_n_2sins_recovers_every_component(monthly_dates) -> None:
    """Offset, trend, annual and semi-annual amplitude/phase are all recovered."""
    dates = monthly_dates(120)
    years = np.asarray(date_datetime2decimal_year(dates))
    year_ref = int(years.mean())
    dt = years - year_ref
    phi1, phi2 = 0.7, -0.4
    truth = (
        10.0
        + 2.0 * dt
        + 3.0 * np.cos(2.0 * np.pi * dt - phi1)
        + 1.0 * np.cos(4.0 * np.pi * dt - phi2)
    )

    model, predict = model_poly1_n_2sins(truth, years)

    assert model["offset"] == pytest.approx(10.0)
    assert model["trend"] == pytest.approx(2.0)
    assert model["annual_amplitude"] == pytest.approx(3.0)
    assert model["half_annual_amplitude"] == pytest.approx(1.0)
    # annual_phase is reported in months: phi / (2 pi) * 12
    assert model["annual_phase"] / 12.0 * 2.0 * np.pi == pytest.approx(phi1)
    np.testing.assert_allclose(predict(years), truth, rtol=1e-9, atol=1e-9)


def test_model_poly1_accepts_datetime_dates(monthly_dates) -> None:
    """Passing ``datetime.date`` epochs gives the same fit as passing decimal years."""
    dates = monthly_dates(60)
    years = np.asarray(date_datetime2decimal_year(dates))
    year_ref = int(years.mean())
    truth = 5.0 + 1.5 * (years - year_ref)

    from_dates, _ = model_poly1(truth, dates)
    from_years, _ = model_poly1(truth, years)

    assert from_dates["offset"] == pytest.approx(from_years["offset"])
    assert from_dates["trend"] == pytest.approx(from_years["trend"])


def test_model_poly1_constant_sigma_scales_uncertainty_only(monthly_dates) -> None:
    """A constant 1-sigma leaves the parameters unchanged and scales their formal errors linearly."""
    dates = monthly_dates(60)
    years = np.asarray(date_datetime2decimal_year(dates))
    truth = 5.0 + 1.5 * (years - int(years.mean())) + 1e-3 * np.sin(13.0 * years)

    unweighted, _ = model_poly1(truth, years)
    sigma_2, _ = model_poly1(truth, years, s_values=np.full_like(truth, 2.0))
    sigma_4, _ = model_poly1(truth, years, s_values=np.full_like(truth, 4.0))

    assert sigma_2["offset"] == pytest.approx(unweighted["offset"])
    assert sigma_2["trend"] == pytest.approx(unweighted["trend"])
    assert sigma_2["s_offset"] == pytest.approx(2.0 * unweighted["s_offset"])
    assert sigma_4["s_trend"] == pytest.approx(2.0 * sigma_2["s_trend"])


def test_model_poly1_zero_sigma_disables_weighting(monthly_dates) -> None:
    """A ``s_values`` array containing a zero falls back to an unweighted fit."""
    dates = monthly_dates(48)
    years = np.asarray(date_datetime2decimal_year(dates))
    truth = 2.0 + 0.4 * (years - int(years.mean()))

    weights = np.full_like(truth, 0.5)
    weights[10] = 0.0

    with_zero, _ = model_poly1(truth, years, s_values=weights)
    unweighted, _ = model_poly1(truth, years)

    assert with_zero["s_offset"] == pytest.approx(unweighted["s_offset"])
    assert with_zero["s_trend"] == pytest.approx(unweighted["s_trend"])


@pytest.mark.parametrize("model_fn", ALL_MODELS, ids=lambda fn: fn.__name__)
def test_model_return_contract(model_fn, monthly_dates) -> None:
    """Every model returns ``(dict, callable)``, a paired ``s_`` key per parameter, and a finite prediction."""
    dates = monthly_dates(120)
    years = np.asarray(date_datetime2decimal_year(dates))
    rng = np.random.default_rng(0)
    values = (
        7.0
        + 1.1 * (years - int(years.mean()))
        + rng.normal(scale=0.05, size=years.size)
    )

    model, predict = model_fn(values, years)

    assert isinstance(model, dict)
    assert callable(predict)
    for key, value in model.items():
        assert np.isfinite(value), key
        if not key.startswith("s_"):
            assert f"s_{key}" in model

    prediction = predict(years)
    assert prediction.shape == values.shape
    assert np.all(np.isfinite(prediction))
