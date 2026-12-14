"""Polynomial and sinusoidal models fitted by weighted least squares.

Each ``model_*`` function fits an offset, a trend (and higher polynomial
terms) and annual / semi-annual sinusoids to a time series.
:func:`ac_as2a_phi` converts cosine / sine coefficients to amplitude and phase.
"""

import datetime
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from ..utils import date_datetime2decimal_year, least_squares


def _normalize_inputs(
    values: ArrayLike, decimal_years: ArrayLike, s_values: ArrayLike | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    values = np.asarray(values)
    decimal_years = np.asarray(decimal_years)
    if np.any(s_values == 0):
        s_values = None
    if s_values is not None:
        s_values = np.asarray(s_values)
    if isinstance(decimal_years[0], (datetime.date, np.datetime64)):
        decimal_years = date_datetime2decimal_year(decimal_years)
    return values, decimal_years, s_values


def ac_as2a_phi(
    a_c: float, a_s: float, s_ac: float = 0, s_as: float = 0, cov_ac_as: float = 0
) -> tuple[float, float, float, float]:
    """Convert the cosine/sine coefficients of a sinusoid to amplitude and phase.

    For a term written as ``a_c * cos(theta) + a_s * sin(theta)``, return the
    equivalent ``a * cos(theta - phi)`` amplitude ``a`` and phase ``phi``, along
    with their uncertainties obtained by first-order (linear) error propagation.

    Parameters
    ----------
    a_c, a_s : float
        Cosine and sine coefficients of the sinusoid.
    s_ac, s_as : float, optional
        1-sigma uncertainties on ``a_c`` and ``a_s``. Default is ``0``.
    cov_ac_as : float, optional
        Covariance between ``a_c`` and ``a_s``. Default is ``0``.

    Returns
    -------
    a : float
        Amplitude, ``hypot(a_c, a_s)``.
    phi : float
        Phase in radians, wrapped to ``[0, 2 * pi)``.
    s_a : float
        1-sigma uncertainty on ``a``. Returned as ``0`` when ``a`` is close to
        zero.
    s_phi : float
        1-sigma uncertainty on ``phi`` in radians. Returned as ``nan`` when
        ``a`` is close to zero, the phase then being undefined.
    """
    phi = np.arctan2(a_s, a_c) % (2 * np.pi)
    a = np.hypot(a_c, a_s)

    if np.isclose(a, 0.0):
        # Phase undifined when amplitude is zero.
        return a, phi, 0.0, np.nan

    s_a = np.sqrt(
        (a_c / a) ** 2 * s_ac**2
        + (a_s / a) ** 2 * s_as**2
        + 2 * a_c * a_s / a**2 * cov_ac_as
    )
    s_phi = np.sqrt(
        (a_c**2 * s_as**2 + a_s**2 * s_ac**2 - 2 * a_c * a_s * cov_ac_as) / a**4
    )
    return a, phi, s_a, s_phi


def model_poly1(
    values: ArrayLike, decimal_years: ArrayLike, s_values: ArrayLike | None = None
) -> tuple[dict, Callable]:
    """Fit an offset plus linear trend to a time series by least squares.

    The fitted model is ``p0 + p1 * (t - year_ref)``, where ``t`` is the decimal
    year and ``year_ref`` is the integer part of the mean epoch.

    Parameters
    ----------
    values : array_like
        Time-series values to fit.
    decimal_years : array_like
        Epochs associated with ``values``, given either as decimal years or as
        ``datetime.date`` / ``numpy.datetime64`` objects (converted internally
        to decimal years).
    s_values : array_like or None, optional
        1-sigma uncertainties on ``values``. When provided and non-zero, they
        are used as least-squares weights ``1 / s_values ** 2``; otherwise the
        fit is unweighted. Default is ``None``.

    Returns
    -------
    model : dict
        Estimated parameters and their 1-sigma formal uncertainties (keys
        prefixed with ``s_``): ``offset`` (units of ``values``) and ``trend``
        (units of ``values`` per year).
    lambda_model : callable
        Function taking a decimal year (or an array of decimal years) and
        returning the value predicted by the fitted model.
    """
    values, decimal_years, s_values = _normalize_inputs(values, decimal_years, s_values)
    if isinstance(decimal_years[0], datetime.date):
        decimal_years = date_datetime2decimal_year(decimal_years)

    year_ref = int(np.mean(decimal_years))
    decimal_years = (decimal_years - year_ref).copy()

    B = values.reshape(values.size, 1)
    decimal_years = decimal_years.reshape(decimal_years.size, 1)
    A = np.hstack([np.ones_like(decimal_years), decimal_years])

    P = None
    if s_values is not None:
        P = 1 / s_values**2

    X, X_sig, _ = least_squares(A, B, P, absolute_sigma=True)

    (p0, p1) = X[:, 0]
    (s_p0, s_p1) = X_sig

    model = {
        "offset": float(p0),
        "s_offset": float(s_p0),
        "trend": float(p1),
        "s_trend": float(s_p1),
    }

    def lambda_model(x):
        return p0 + p1 * (x - year_ref)

    return model, lambda_model


def model_poly2(
    values: ArrayLike, decimal_years: ArrayLike, s_values: ArrayLike | None = None
) -> tuple[dict, Callable]:
    """Fit an offset plus quadratic polynomial to a time series by least squares.

    The fitted model is ``p0 + p1 * (t - year_ref) + p2 * (t - year_ref) ** 2``,
    where ``t`` is the decimal year and ``year_ref`` is the integer part of the
    mean epoch.

    Parameters
    ----------
    values : array_like
        Time-series values to fit.
    decimal_years : array_like
        Epochs associated with ``values``, given either as decimal years or as
        ``datetime.date`` / ``numpy.datetime64`` objects (converted internally
        to decimal years).
    s_values : array_like or None, optional
        1-sigma uncertainties on ``values``. When provided and non-zero, they
        are used as least-squares weights ``1 / s_values ** 2``; otherwise the
        fit is unweighted. Default is ``None``.

    Returns
    -------
    model : dict
        Estimated parameters and their 1-sigma formal uncertainties (keys
        prefixed with ``s_``): ``offset`` (units of ``values``), ``trend``
        (units of ``values`` per year) and ``acceleration`` (units of
        ``values`` per year squared).
    lambda_model : callable
        Function taking a decimal year (or an array of decimal years) and
        returning the value predicted by the fitted model.
    """
    values, decimal_years, s_values = _normalize_inputs(values, decimal_years, s_values)
    if isinstance(decimal_years[0], datetime.date):
        decimal_years = date_datetime2decimal_year(decimal_years)

    year_ref = int(np.mean(decimal_years))
    decimal_years = (decimal_years - year_ref).copy()

    B = values.reshape(values.size, 1)
    decimal_years = decimal_years.reshape(decimal_years.size, 1)
    A = np.hstack([np.ones_like(decimal_years), decimal_years, decimal_years**2])

    P = None
    if s_values is not None:
        P = 1 / s_values**2

    X, X_sig, _ = least_squares(A, B, P, absolute_sigma=True)

    (p0, p1, p2) = X[:, 0]
    (s_p0, s_p1, s_p2) = X_sig

    model = {
        "offset": float(p0),
        "s_offset": float(s_p0),
        "trend": float(p1),
        "s_trend": float(s_p1),
        "acceleration": float(p2),
        "s_acceleration": float(s_p2),
    }

    def lambda_model(x):
        return p0 + p1 * (x - year_ref) + p2 * (x - year_ref) ** 2

    return model, lambda_model


def model_poly1_n_1sin(
    values: ArrayLike, decimal_years: ArrayLike, s_values: ArrayLike | None = None
) -> tuple[dict, Callable]:
    """Fit an offset, a linear trend and an annual sinusoid by least squares.

    The fitted model is ``p0 + p1 * (t - year_ref)`` plus a 1 cycle/year
    sinusoid, where ``t`` is the decimal year and ``year_ref`` is the integer
    part of the mean epoch.

    Parameters
    ----------
    values : array_like
        Time-series values to fit.
    decimal_years : array_like
        Epochs associated with ``values``, given either as decimal years or as
        ``datetime.date`` / ``numpy.datetime64`` objects (converted internally
        to decimal years).
    s_values : array_like or None, optional
        1-sigma uncertainties on ``values``. When provided and non-zero, they
        are used as least-squares weights ``1 / s_values ** 2``; otherwise the
        fit is unweighted. Default is ``None``.

    Returns
    -------
    model : dict
        Estimated parameters and their 1-sigma formal uncertainties (keys
        prefixed with ``s_``): ``offset`` (units of ``values``), ``trend``
        (units of ``values`` per year), ``annual_amplitude`` (units of
        ``values``) and ``annual_phase``.
    lambda_model : callable
        Function taking a decimal year (or an array of decimal years) and
        returning the value predicted by the fitted model.

    Notes
    -----
    The annual term is written ``a * cos(2 * pi * (t - year_ref) - phi)``,
    with ``phi`` in [0, 2 pi). ``annual_phase`` is ``phi`` converted to
    months: the time of the annual maximum, in months after 1 January (in
    [0, 12)). Since ``year_ref`` is an integer, it does not depend on
    ``year_ref``.
    """
    values, decimal_years, s_values = _normalize_inputs(values, decimal_years, s_values)
    if isinstance(decimal_years[0], (datetime.date, np.datetime64)):
        decimal_years = date_datetime2decimal_year(decimal_years)

    year_ref = int(np.mean(decimal_years))
    decimal_years = (decimal_years - year_ref).copy()

    B = values.reshape(values.size, 1)
    decimal_years = decimal_years.reshape(decimal_years.size, 1)
    A = np.hstack(
        [
            np.ones_like(decimal_years),
            decimal_years,
            np.cos(2 * np.pi * decimal_years),
            np.sin(2 * np.pi * decimal_years),
        ]
    )

    P = None
    if s_values is not None:
        P = 1 / s_values**2

    X, X_sig, X_cov = least_squares(A, B, P, absolute_sigma=True)

    (p0, p1, a1c, a1s) = X[:, 0]
    (s_p0, s_p1, s_a1c, s_a1s) = X_sig

    a1, phi1, s_a1, s_phi1 = ac_as2a_phi(
        a1c, a1s, s_ac=s_a1c, s_as=s_a1s, cov_ac_as=X_cov[2, 3]
    )

    model = {
        "offset": float(p0),
        "s_offset": float(s_p0),
        "trend": float(p1),
        "s_trend": float(s_p1),
        "annual_amplitude": float(a1),
        "s_annual_amplitude": float(s_a1),
        "annual_phase": float(phi1 / np.pi * 6),
        "s_annual_phase": float(s_phi1 / np.pi * 6),
    }

    def lambda_model(x):
        return p0 + p1 * (x - year_ref) + a1 * np.cos(2 * np.pi * (x - year_ref) - phi1)

    return model, lambda_model


def model_poly1_n_2sins(
    values: ArrayLike, decimal_years: ArrayLike, s_values: ArrayLike | None = None
) -> tuple[dict, Callable]:
    """Fit an offset, a linear trend and annual + semi-annual sinusoids.

    The fit is done by least squares. The model is ``p0 + p1 * (t - year_ref)``
    plus a 1 cycle/year and a 2 cycle/year sinusoid, where ``t`` is the decimal
    year and ``year_ref`` is the integer part of the mean epoch.

    Parameters
    ----------
    values : array_like
        Time-series values to fit.
    decimal_years : array_like
        Epochs associated with ``values``, given either as decimal years or as
        ``datetime.date`` / ``numpy.datetime64`` objects (converted internally
        to decimal years).
    s_values : array_like or None, optional
        1-sigma uncertainties on ``values``. When provided and non-zero, they
        are used as least-squares weights ``1 / s_values ** 2``; otherwise the
        fit is unweighted. Default is ``None``.

    Returns
    -------
    model : dict
        Estimated parameters and their 1-sigma formal uncertainties (keys
        prefixed with ``s_``): ``offset`` (units of ``values``), ``trend``
        (units of ``values`` per year), ``annual_amplitude`` and
        ``half_annual_amplitude`` (units of ``values``), ``annual_phase`` and
        ``half_annual_phase``.
    lambda_model : callable
        Function taking a decimal year (or an array of decimal years) and
        returning the value predicted by the fitted model.

    Notes
    -----
    The periodic terms are written ``a1 * cos(2 * pi * (t - year_ref) - phi1)``
    and ``a2 * cos(4 * pi * (t - year_ref) - phi2)``, with phases in
    [0, 2 pi). They are converted to months: ``annual_phase`` is the time of
    the annual maximum, in months after 1 January (in [0, 12)), and
    ``half_annual_phase`` the time of the first semi-annual maximum (in
    [0, 6)). Since ``year_ref`` is an integer, they do not depend on
    ``year_ref``.
    """
    values, decimal_years, s_values = _normalize_inputs(values, decimal_years, s_values)
    if isinstance(decimal_years[0], (datetime.date, np.datetime64)):
        decimal_years = date_datetime2decimal_year(decimal_years)

    year_ref = int(np.mean(decimal_years))
    decimal_years = (decimal_years - year_ref).copy()

    B = values.reshape(values.size, 1)
    decimal_years = decimal_years.reshape(decimal_years.size, 1)
    A = np.hstack(
        [
            np.ones_like(decimal_years),
            decimal_years,
            np.cos(2 * np.pi * decimal_years),
            np.sin(2 * np.pi * decimal_years),
            np.cos(4 * np.pi * decimal_years),
            np.sin(4 * np.pi * decimal_years),
        ]
    )

    P = None
    if s_values is not None:
        P = 1 / s_values**2

    X, X_sig, X_cov = least_squares(A, B, P, absolute_sigma=True)

    (p0, p1, a1c, a1s, a2c, a2s) = X[:, 0]
    (s_p0, s_p1, s_a1c, s_a1s, s_a2c, s_a2s) = X_sig

    a1, phi1, s_a1, s_phi1 = ac_as2a_phi(
        a1c, a1s, s_ac=s_a1c, s_as=s_a1s, cov_ac_as=X_cov[2, 3]
    )
    a2, phi2, s_a2, s_phi2 = ac_as2a_phi(
        a2c, a2s, s_ac=s_a2c, s_as=s_a2s, cov_ac_as=X_cov[4, 5]
    )

    model = {
        "offset": float(p0),
        "s_offset": float(s_p0),
        "trend": float(p1),
        "s_trend": float(s_p1),
        "annual_amplitude": float(a1),
        "s_annual_amplitude": float(s_a1),
        "annual_phase": float(phi1 / (2 * np.pi) * 12),
        "s_annual_phase": float(s_phi1 / (2 * np.pi) * 12),
        "half_annual_amplitude": float(a2),
        "s_half_annual_amplitude": float(s_a2),
        "half_annual_phase": float(phi2 / (2 * np.pi * 2) * 12),
        "s_half_annual_phase": float(s_phi2 / (2 * np.pi * 2) * 12),
    }

    def lambda_model(x):
        return (
            p0
            + p1 * (x - year_ref)
            + a1 * np.cos(2 * np.pi * (x - year_ref) - phi1)
            + a2 * np.cos(4 * np.pi * (x - year_ref) - phi2)
        )

    return model, lambda_model


def model_poly2_n_2sins(
    values: ArrayLike, decimal_years: ArrayLike, s_values: ArrayLike | None = None
) -> tuple[dict, Callable]:
    """Fit a quadratic polynomial plus annual + semi-annual sinusoids.

    The fit is done by least squares. The model is
    ``p0 + p1 * (t - year_ref) + p2 * (t - year_ref) ** 2`` plus a 1 cycle/year
    and a 2 cycle/year sinusoid, where ``t`` is the decimal year and
    ``year_ref`` is the integer part of the mean epoch.

    Parameters
    ----------
    values : array_like
        Time-series values to fit.
    decimal_years : array_like
        Epochs associated with ``values``, given either as decimal years or as
        ``datetime.date`` / ``numpy.datetime64`` objects (converted internally
        to decimal years).
    s_values : array_like or None, optional
        1-sigma uncertainties on ``values``. When provided and non-zero, they
        are used as least-squares weights ``1 / s_values ** 2``; otherwise the
        fit is unweighted. Default is ``None``.

    Returns
    -------
    model : dict
        Estimated parameters and their 1-sigma formal uncertainties (keys
        prefixed with ``s_``): ``offset`` (units of ``values``), ``trend``
        (units of ``values`` per year), ``acceleration`` (units of ``values``
        per year squared), ``annual_amplitude`` and ``half_annual_amplitude``
        (units of ``values``), ``annual_phase`` and ``half_annual_phase``.
    lambda_model : callable
        Function taking a decimal year (or an array of decimal years) and
        returning the value predicted by the fitted model.

    Notes
    -----
    The periodic terms are written ``a1 * cos(2 * pi * (t - year_ref) - phi1)``
    and ``a2 * cos(4 * pi * (t - year_ref) - phi2)``, with phases in
    [0, 2 pi). They are converted to months: ``annual_phase`` is the time of
    the annual maximum, in months after 1 January (in [0, 12)), and
    ``half_annual_phase`` the time of the first semi-annual maximum (in
    [0, 6)). Since ``year_ref`` is an integer, they do not depend on
    ``year_ref``.
    """
    values, decimal_years, s_values = _normalize_inputs(values, decimal_years, s_values)
    if isinstance(decimal_years[0], (datetime.date, np.datetime64)):
        decimal_years = date_datetime2decimal_year(decimal_years)

    year_ref = int(np.mean(decimal_years))
    decimal_years = (decimal_years - year_ref).copy()

    B = values.reshape(values.size, 1)
    decimal_years = decimal_years.reshape(decimal_years.size, 1)
    A = np.hstack(
        [
            np.ones_like(decimal_years),
            decimal_years,
            decimal_years**2,
            np.cos(2 * np.pi * decimal_years),
            np.sin(2 * np.pi * decimal_years),
            np.cos(4 * np.pi * decimal_years),
            np.sin(4 * np.pi * decimal_years),
        ]
    )

    P = None
    if s_values is not None:
        P = 1 / s_values**2

    X, X_sig, X_cov = least_squares(A, B, P, absolute_sigma=True)

    (p0, p1, p2, a1c, a1s, a2c, a2s) = X[:, 0]
    (s_p0, s_p1, s_p2, s_a1c, s_a1s, s_a2c, s_a2s) = X_sig

    a1, phi1, s_a1, s_phi1 = ac_as2a_phi(
        a1c, a1s, s_ac=s_a1c, s_as=s_a1s, cov_ac_as=X_cov[3, 4]
    )
    a2, phi2, s_a2, s_phi2 = ac_as2a_phi(
        a2c, a2s, s_ac=s_a2c, s_as=s_a2s, cov_ac_as=X_cov[5, 6]
    )

    model = {
        "offset": float(p0),
        "s_offset": float(s_p0),
        "trend": float(p1),
        "s_trend": float(s_p1),
        "acceleration": float(p2),
        "s_acceleration": float(s_p2),
        "annual_amplitude": float(a1),
        "s_annual_amplitude": float(s_a1),
        "annual_phase": float(phi1 / np.pi * 6),
        "s_annual_phase": float(s_phi1 / np.pi * 6),
        "half_annual_amplitude": float(a2),
        "s_half_annual_amplitude": float(s_a2),
        "half_annual_phase": float(phi2 / np.pi * 3),
        "s_half_annual_phase": float(s_phi2 / np.pi * 3),
    }

    def lambda_model(x):
        return (
            p0
            + p1 * (x - year_ref)
            + p2 * (x - year_ref) ** 2
            + a1 * np.cos(2 * np.pi * (x - year_ref) - phi1)
            + a2 * np.cos(4 * np.pi * (x - year_ref) - phi2)
        )

    return model, lambda_model


def model_poly2_n_1sin(
    values: ArrayLike, decimal_years: ArrayLike, s_values: ArrayLike | None = None
) -> tuple[dict, Callable]:
    """Fit a quadratic polynomial plus an annual sinusoid by least squares.

    The model is ``p0 + p1 * (t - year_ref) + p2 * (t - year_ref) ** 2`` plus a
    1 cycle/year sinusoid, where ``t`` is the decimal year and ``year_ref`` is
    the integer part of the mean epoch.

    Parameters
    ----------
    values : array_like
        Time-series values to fit.
    decimal_years : array_like
        Epochs associated with ``values``, given either as decimal years or as
        ``datetime.date`` / ``numpy.datetime64`` objects (converted internally
        to decimal years).
    s_values : array_like or None, optional
        1-sigma uncertainties on ``values``. When provided and non-zero, they
        are used as least-squares weights ``1 / s_values ** 2``; otherwise the
        fit is unweighted. Default is ``None``.

    Returns
    -------
    model : dict
        Estimated parameters and their 1-sigma formal uncertainties (keys
        prefixed with ``s_``): ``offset`` (units of ``values``), ``trend``
        (units of ``values`` per year), ``acceleration`` (units of ``values``
        per year squared), ``annual_amplitude`` (units of ``values``) and
        ``annual_phase``.
    lambda_model : callable
        Function taking a decimal year (or an array of decimal years) and
        returning the value predicted by the fitted model.

    Notes
    -----
    The annual term is written ``a * cos(2 * pi * (t - year_ref) - phi)``,
    with ``phi`` in [0, 2 pi). ``annual_phase`` is ``phi`` converted to
    months: the time of the annual maximum, in months after 1 January (in
    [0, 12)). Since ``year_ref`` is an integer, it does not depend on
    ``year_ref``.
    """
    values, decimal_years, s_values = _normalize_inputs(values, decimal_years, s_values)
    if isinstance(decimal_years[0], datetime.date):
        decimal_years = date_datetime2decimal_year(decimal_years)

    year_ref = int(np.mean(decimal_years))
    decimal_years = (decimal_years - year_ref).copy()

    B = values.reshape(values.size, 1)
    decimal_years = decimal_years.reshape(decimal_years.size, 1)
    A = np.hstack(
        [
            np.ones_like(decimal_years),
            decimal_years,
            decimal_years**2,
            np.cos(2 * np.pi * decimal_years),
            np.sin(2 * np.pi * decimal_years),
        ]
    )

    P = None
    if s_values is not None:
        P = 1 / s_values**2

    X, X_sig, X_cov = least_squares(A, B, P, absolute_sigma=True)

    (p0, p1, p2, a1c, a1s) = X[:, 0]
    (s_p0, s_p1, s_p2, s_a1c, s_a1s) = X_sig

    a1, phi1, s_a1, s_phi1 = ac_as2a_phi(
        a1c, a1s, s_ac=s_a1c, s_as=s_a1s, cov_ac_as=X_cov[3, 4]
    )

    model = {
        "offset": float(p0),
        "s_offset": float(s_p0),
        "trend": float(p1),
        "s_trend": float(s_p1),
        "acceleration": float(p2),
        "s_acceleration": float(s_p2),
        "annual_amplitude": float(a1),
        "s_annual_amplitude": float(s_a1),
        "annual_phase": float(phi1 / np.pi * 6),
        "s_annual_phase": float(s_phi1 / np.pi * 6),
    }

    def lambda_model(x):
        return (
            p0
            + p1 * (x - year_ref)
            + p2 * (x - year_ref) ** 2
            + a1 * np.cos(2 * np.pi * (x - year_ref) - phi1)
        )

    return model, lambda_model


def model_poly3_n_2sins(
    values: ArrayLike, decimal_years: ArrayLike, s_values: ArrayLike | None = None
) -> tuple[dict, Callable]:
    """Fit a cubic polynomial plus annual + semi-annual sinusoids.

    The fit is done by least squares. The model is
    ``p0 + p1 * (t - year_ref) + p2 * (t - year_ref) ** 2
    + p3 * (t - year_ref) ** 3`` plus a 1 cycle/year and a 2 cycle/year
    sinusoid, where ``t`` is the decimal year and ``year_ref`` is the integer
    part of the mean epoch.

    Parameters
    ----------
    values : array_like
        Time-series values to fit.
    decimal_years : array_like
        Epochs associated with ``values``, given either as decimal years or as
        ``datetime.date`` / ``numpy.datetime64`` objects (converted internally
        to decimal years).
    s_values : array_like or None, optional
        1-sigma uncertainties on ``values``. When provided and non-zero, they
        are used as least-squares weights ``1 / s_values ** 2``; otherwise the
        fit is unweighted. Default is ``None``.

    Returns
    -------
    model : dict
        Estimated parameters and their 1-sigma formal uncertainties (keys
        prefixed with ``s_``): ``offset`` (units of ``values``), ``trend``
        (units of ``values`` per year), ``acceleration`` (units of ``values``
        per year squared), ``jerk`` (units of ``values`` per year cubed),
        ``annual_amplitude`` and ``half_annual_amplitude`` (units of
        ``values``), ``annual_phase`` and ``half_annual_phase``.
    lambda_model : callable
        Function taking a decimal year (or an array of decimal years) and
        returning the value predicted by the fitted model.

    Notes
    -----
    The periodic terms are written ``a1 * cos(2 * pi * (t - year_ref) - phi1)``
    and ``a2 * cos(4 * pi * (t - year_ref) - phi2)``, with phases in
    [0, 2 pi). They are converted to months: ``annual_phase`` is the time of
    the annual maximum, in months after 1 January (in [0, 12)), and
    ``half_annual_phase`` the time of the first semi-annual maximum (in
    [0, 6)). Since ``year_ref`` is an integer, they do not depend on
    ``year_ref``.
    """
    values, decimal_years, s_values = _normalize_inputs(values, decimal_years, s_values)
    if isinstance(decimal_years[0], datetime.date):
        decimal_years = date_datetime2decimal_year(decimal_years)

    year_ref = int(np.mean(decimal_years))
    decimal_years = (decimal_years - year_ref).copy()

    B = values.reshape(values.size, 1)
    decimal_years = decimal_years.reshape(decimal_years.size, 1)
    A = np.hstack(
        [
            np.ones_like(decimal_years),
            decimal_years,
            decimal_years**2,
            decimal_years**3,
            np.cos(2 * np.pi * decimal_years),
            np.sin(2 * np.pi * decimal_years),
            np.cos(4 * np.pi * decimal_years),
            np.sin(4 * np.pi * decimal_years),
        ]
    )

    P = None
    if s_values is not None:
        P = 1 / s_values**2

    X, X_sig, X_cov = least_squares(A, B, P, absolute_sigma=True)

    (p0, p1, p2, p3, a1c, a1s, a2c, a2s) = X[:, 0]
    (s_p0, s_p1, s_p2, s_p3, s_a1c, s_a1s, s_a2c, s_a2s) = X_sig

    a1, phi1, s_a1, s_phi1 = ac_as2a_phi(
        a1c, a1s, s_ac=s_a1c, s_as=s_a1s, cov_ac_as=X_cov[4, 5]
    )
    a2, phi2, s_a2, s_phi2 = ac_as2a_phi(
        a2c, a2s, s_ac=s_a2c, s_as=s_a2s, cov_ac_as=X_cov[6, 7]
    )

    model = {
        "offset": float(p0),
        "s_offset": float(s_p0),
        "trend": float(p1),
        "s_trend": float(s_p1),
        "acceleration": float(p2),
        "s_acceleration": float(s_p2),
        "jerk": float(p3),
        "s_jerk": float(s_p3),
        "annual_amplitude": float(a1),
        "s_annual_amplitude": float(s_a1),
        "annual_phase": float(phi1 / np.pi * 6),
        "s_annual_phase": float(s_phi1 / np.pi * 6),
        "half_annual_amplitude": float(a2),
        "s_half_annual_amplitude": float(s_a2),
        "half_annual_phase": float(phi2 / np.pi * 3),
        "s_half_annual_phase": float(s_phi2 / np.pi * 3),
    }

    def lambda_model(x):
        return (
            p0
            + p1 * (x - year_ref)
            + p2 * (x - year_ref) ** 2
            + p3 * (x - year_ref) ** 3
            + a1 * np.cos(2 * np.pi * (x - year_ref) - phi1)
            + a2 * np.cos(4 * np.pi * (x - year_ref) - phi2)
        )

    return model, lambda_model
