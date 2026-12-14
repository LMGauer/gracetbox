"""Miscellaneous helpers.

Date conversions, period formatting, multiprocessing helpers, console
progress output and weighted least squares.
"""

import configparser
import datetime
import os
import time
from multiprocessing import get_context
from multiprocessing.context import BaseContext

import numba
import numpy as np
import pandas as pda
from dateutil.relativedelta import relativedelta

from .mssa_backend import (
    mssa_reconstruct_numpy,
    mssa_reconstruct_pymssa,
    mssa_reconstruct_torch,
    mssa_reconstruct_torch_batch,
    resolve_mssa_backend,
)

red = "\033[1;31;40m"
green = "\033[1;32;40m"
yellow = "\033[0;33;40m"
blue = "\033[0;34;40m"
rem_color = "\033[0m"


def worker_multi_args(args):
    """Call a function with positional arguments, for use as a pool worker.

    Parameters
    ----------
    args : tuple
        A ``(func, args_tuple)`` pair. ``func`` is called as
        ``func(*args_tuple)``.

    Returns
    -------
    object
        The value returned by ``func``.
    """
    return args[0](*args[1])


def worker_multi_args_no_return(args):
    """Call a function with positional arguments and discard its result.

    Parameters
    ----------
    args : tuple
        A ``(func, args_tuple)`` pair. ``func`` is called as
        ``func(*args_tuple)`` and its return value is dropped.

    Returns
    -------
    None
    """
    _ = args[0](*args[1])


def multiprocessing_context() -> BaseContext:
    """Return the safe multiprocessing context used by gracetbox.

    ``fork`` is unsafe after numerical libraries have created native threads
    (for example OpenBLAS or jemalloc).  A local context avoids changing the
    application's global start method while ensuring workers start cleanly.
    """
    return get_context("spawn")


def available_cpus() -> int:
    """Return CPU workers count, optionally capped by GRACETBOX_MAX_CPUS."""
    try:
        n_cpu = len(os.sched_getaffinity(0))
    except AttributeError:
        n_cpu = os.cpu_count() or 1

    env_cap = os.environ.get("GRACETBOX_MAX_CPUS", "").strip()
    if env_cap:
        try:
            cap = max(1, int(env_cap))
            n_cpu = min(n_cpu, cap)
        except ValueError:
            pass
    return max(1, n_cpu)


def date_yyyymmdd2datetime(date: int | float) -> datetime.date:
    """Convert a ``YYYYMMDD`` number to a :class:`datetime.date`.

    Parameters
    ----------
    date : int or float
        Date encoded as the 8-digit integer ``YYYYMMDD`` (e.g. ``20050115``).

    Returns
    -------
    datetime.date
        The corresponding calendar date.
    """
    return datetime.date(int(str(date)[0:4]), int(str(date)[4:6]), int(str(date)[6:8]))


def date_decimal_year2datetime(date: float) -> datetime.date:
    """Convert a decimal year to a :class:`datetime.date`.

    The fractional part is interpreted as a fraction of that calendar year's
    total duration (accounting for leap years).

    Parameters
    ----------
    date : float
        Decimal year (e.g. ``2005.5``).

    Returns
    -------
    datetime.date
        The corresponding calendar date.
    """
    year = int(date)
    left = date - year

    base = datetime.date(year, 1, 1)
    result = base + datetime.timedelta(
        seconds=(base.replace(year=base.year + 1) - base).total_seconds() * left
    )
    return result


def date_datetime2decimal_year(
    date: datetime.date | list | np.ndarray,
) -> float | list[float] | np.ndarray:
    """Convert a date (or a collection of dates) to a decimal year.

    The decimal year is computed as ``year + day_of_year / 365.25``.

    Parameters
    ----------
    date : datetime.date or numpy.datetime64 or list or numpy.ndarray
        A single date or a list/array of dates. ``numpy.datetime64`` values are
        converted to :class:`datetime.date` first.

    Returns
    -------
    float or list of float or numpy.ndarray
        The decimal year(s), with the same container type as ``date``.
    """
    if isinstance(date, np.datetime64):
        date = pda.to_datetime(date).date()

    elif isinstance(date, list):
        return [date_datetime2decimal_year(d) for d in date]

    elif isinstance(date, np.ndarray):
        return np.array([date_datetime2decimal_year(d) for d in date])

    base = datetime.date(date.year, 1, 1)
    delta = date - base
    return date.year + delta.days / 365.25


def date_middle_month(date1: datetime.date, date2: datetime.date) -> datetime.date:
    """Return the midpoint date between two dates, snapped to the 15th when close.

    If the midpoint's day of month is within 6 days of the 15th, it is moved to
    the 15th.

    Parameters
    ----------
    date1, date2 : datetime.date
        Start and end dates of the interval.

    Returns
    -------
    datetime.date
        The (possibly snapped) midpoint date.
    """
    delta_time = date2 - date1
    middle_month_date = date1 + relativedelta(days=(delta_time / 2).days)
    if abs(middle_month_date.day - 15) <= 6:
        middle_month_date = middle_month_date.replace(day=15)
    return middle_month_date


def list_date2list_periods(
    list_date: list[datetime.date],
) -> list[tuple[datetime.date]]:
    """Group a list of dates into runs of consecutive months.

    Dates are sorted and de-duplicated, then split into groups: two successive
    dates belong to the same group when they are about 30 days apart (within a
    2-day tolerance).

    Parameters
    ----------
    list_date : list of datetime.date
        Dates to group.

    Returns
    -------
    list of tuple of datetime.date
        One tuple per run of consecutive months, in chronological order.
    """
    list_periods, period = [], []
    for date in list(sorted(list(set(list_date)))):
        if len(period) == 0:
            period.append(date)
        else:
            if abs((date - period[-1]).days - 30) <= 2:
                period.append(date)
            else:
                list_periods.append(tuple(period))
                period = [date]
    if len(period) > 0:
        list_periods.append(tuple(period))
    return list_periods


def list_periods2periods_str(list_periods: list[tuple[datetime.date]]) -> str:
    """Format grouped date periods as a human-readable string.

    Parameters
    ----------
    list_periods : list of tuple of datetime.date
        Groups of dates, as returned by :func:`list_date2list_periods`.

    Returns
    -------
    str
        The periods joined by ``"; "``; each period with more than one date is
        rendered as ``"<first> -> <last>"``, single-date periods as the date
        itself.
    """
    return "; ".join(
        f"{period[0]} -> {period[-1]}" if len(period) > 1 else f"{period[0]:}"
        for period in list_periods
    )


def list_date2periods_str(list_date: list[datetime.date]) -> str:
    """Group a list of dates into consecutive-month periods and format them.

    Convenience wrapper chaining :func:`list_date2list_periods` and
    :func:`list_periods2periods_str`.

    Parameters
    ----------
    list_date : list of datetime.date
        Dates to summarise.

    Returns
    -------
    str
        Human-readable summary of the periods spanned by ``list_date``.
    """
    return list_periods2periods_str(list_date2list_periods(list_date))


def ts_fill_with_nan(
    dates: list[datetime.date], values: list[float]
) -> tuple[list[datetime.date], list[float]]:
    """Resample a monthly time series onto a regular monthly grid, filling gaps with NaN.

    The output grid has one entry per calendar month, dated the 15th, from
    January of the first year to December of the last year covered by ``dates``.
    A month present in ``dates`` keeps its value; a missing month gets
    ``float("nan")``.

    Parameters
    ----------
    dates : list of datetime.date
        Dates of the input samples.
    values : array_like
        Values aligned with ``dates`` (indexed by a boolean mask, so an array
        is expected).

    Returns
    -------
    new_dates : list of datetime.date
        The regular monthly dates (the 15th of each month).
    new_values : list of float
        Values aligned with ``new_dates``, ``nan`` where the month was missing.
    """
    new_dates, new_values = [], []
    date_min, date_max = min(dates), max(dates)

    for year in range(date_min.year, date_max.year + 1):
        for month in range(1, 13):
            date = datetime.date(year, month, 15)
            if date >= date_min or date <= date_max:
                new_dates.append(date)
                if date in dates:
                    new_values.append(values[dates == date][0])
                else:
                    new_values.append(float("nan"))
    return new_dates, new_values


def _resolve_mssa_backend(backend: str) -> tuple[str, str | None]:
    """Resolve a backend string (with 'auto'/env override support) into an (engine, device) pair.

    Meant to be called once per outer M-SSA call, not per pixel/row.
    """
    env_backend = os.environ.get("GRACETBOX_MSSA_BACKEND", "").strip().lower()
    valid_env_backends = {"numpy", "torch_cpu", "torch_gpu", "pymssa"}
    if backend == "auto" and env_backend in valid_env_backends:
        backend = env_backend
    return resolve_mssa_backend(backend)  # type: ignore[arg-type]


def _mssa_inner(
    data: np.ndarray,
    window_size: int | None,
    n_components: int,
    return_components: bool = False,
    backend: str = "auto",
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Reconstruct one ``(T, K)`` multichannel series by M-SSA.

    The series is normalised, reconstructed by the selected backend and
    de-normalised.
    """
    T, K = data.shape

    # ---- 1. Normalize ----
    data_mean = np.mean(data, axis=0)  # (K,)
    data_std = np.std(data, axis=0)  # (K,)
    safe_data_std = np.where(data_std == 0, 1.0, data_std)
    data_centered = (data - data_mean) / safe_data_std  # (T, K)

    resolved_engine, device = _resolve_mssa_backend(backend)

    # ---- 2. Fit M-SSA (engine-specific; returns normalized reconstruction/components) ----
    if resolved_engine == "torch":
        out = mssa_reconstruct_torch(
            data_centered,
            window_size=window_size,
            n_components=n_components,
            return_components=return_components,
            device=device,
        )
    elif resolved_engine == "numpy":
        out = mssa_reconstruct_numpy(
            data_centered,
            window_size=window_size,
            n_components=n_components,
            return_components=return_components,
        )
    elif resolved_engine == "pymssa":
        out = mssa_reconstruct_pymssa(
            data_centered,
            window_size=window_size,
            n_components=n_components,
            return_components=return_components,
        )
    else:
        raise ValueError(f"Unsupported MSSA backend: {resolved_engine}")

    # ---- 3. De-normalize (shared across all engines) ----
    if not return_components:
        reconstructed = out * safe_data_std[:, np.newaxis] + data_mean[:, np.newaxis]
        return reconstructed

    components, singular_values = out  # type: ignore[misc]
    components = components * safe_data_std[:, np.newaxis, np.newaxis]
    components[:, :, 0] += data_mean[:, np.newaxis]
    return components, singular_values


def _mssa_inner_batch(
    data_list: list[np.ndarray],
    window_size: int | None,
    n_components: int,
    return_components: bool = False,
    backend: str = "auto",
) -> list:
    """Batch version of :func:`_mssa_inner`.

    Normalises, processes and de-normalises several pixels at once, using
    batch SVD on the GPU when available.

    Parameters
    ----------
    data_list : list of numpy.ndarray
        ``(T, K)`` arrays, one per pixel.
    window_size : int or None
        M-SSA window size.
    n_components : int
        Number of components to retain.
    return_components : bool, default False
        If True, return ``(components, singular_values)`` per pixel.
    backend : str, default "auto"
        One of ``"auto"``, ``"numpy"``, ``"torch_cpu"``, ``"torch_gpu"`` or
        ``"pymssa"``.

    Returns
    -------
    list
        ``(K, T)`` arrays, or ``((K, T, R), s_r)`` tuples when
        ``return_components`` is True.
    """
    if not data_list:
        return []

    resolved_engine, device = _resolve_mssa_backend(backend)

    if resolved_engine == "torch":
        # Normalize each pixel independently
        means = [np.mean(d, axis=0) for d in data_list]  # list of (K,)
        stds = [np.std(d, axis=0) for d in data_list]  # list of (K,)
        safe_stds = [np.where(s == 0, 1.0, s) for s in stds]
        data_centered_list = [
            (d - m) / s for d, m, s in zip(data_list, means, safe_stds, strict=False)
        ]

        raw = mssa_reconstruct_torch_batch(
            data_centered_list,
            window_size=window_size,
            n_components=n_components,
            return_components=return_components,
            device=device,
        )

        if not return_components:
            return [
                out * s[:, np.newaxis] + m[:, np.newaxis]
                for out, m, s in zip(raw, means, safe_stds, strict=False)
            ]
        else:
            results = []
            for (components, svs), m, s in zip(raw, means, safe_stds, strict=False):
                components = components * s[:, np.newaxis, np.newaxis]
                components[:, :, 0] += m[:, np.newaxis]
                results.append((components, svs))
            return results

    # Fallback: sequential (numpy, pymssa); backend already resolved, avoids re-reading env vars per pixel.
    return [
        _mssa_inner(d, window_size, n_components, return_components, resolved_engine)
        for d in data_list
    ]


def print_processings(processings: list | dict, depth: int = 0) -> str:
    """Render a nested processing history as an indented multi-line string.

    Parameters
    ----------
    processings : str or list or dict
        Processing history. Strings are rendered as a single ``+`` item, lists
        are rendered item by item, and dicts render each key as a heading
        followed by its (recursively rendered) value.
    depth : int, optional
        Current nesting level, controlling indentation. Default is ``0``.

    Returns
    -------
    str
        The formatted, newline-terminated representation.
    """
    if isinstance(processings, str):
        return " " * 28 + " |  " * depth + f" + {processings}\n"

    elif isinstance(processings, list):
        if len(processings) == 0:
            return " " * 28
        elif len(processings) >= 1:
            desc_string = ""
            for process_step in processings:
                desc_string += print_processings(process_step, depth)
            return desc_string

    elif isinstance(processings, dict):
        desc_string = ""
        for key in processings:
            desc_string += " " * 28 + " |  " * (depth - 1) + key + "\n"
            desc_string += print_processings(processings[key], depth + 1)
        return desc_string

    return ""


def read_solutions_ini(filename: str) -> dict:
    """Read an INI file into a nested dictionary.

    Parameters
    ----------
    filename : str
        Path to the INI file.

    Returns
    -------
    dict
        Mapping of section name to a ``{key: value}`` dictionary of that
        section's entries.
    """
    solutions = configparser.ConfigParser()
    solutions.read(filename)
    return {section: dict(solutions[section]) for section in solutions.sections()}


def get_window_size() -> tuple[int, int]:
    """Return the terminal size, with a fallback when it cannot be determined.

    Returns
    -------
    tuple of int
        ``(columns, rows)`` of the terminal, or ``(90, 30)`` if the size query
        fails (e.g. no attached terminal).
    """
    try:
        win_columns, win_rows = os.get_terminal_size()
    except OSError:
        win_columns, win_rows = 90, 30
    win_rows = int(win_rows)
    win_columns = int(win_columns)
    return win_columns, win_rows


def print_start(name: str) -> list[float]:
    """Print a start banner and return a fresh timing accumulator.

    Parameters
    ----------
    name : str
        Label shown in the banner (upper-cased).

    Returns
    -------
    list of float
        A one-element list holding the current time, to be passed to
        :func:`print_step` and :func:`print_end`.
    """
    win_columns, _ = get_window_size()

    title = "-" * win_columns + "\n"

    name = red + name.upper() + rem_color
    time_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    remaining_width = win_columns - len(time_str) - 21 + len(red) + len(rem_color)
    title += f"##########{name:^{remaining_width}}{time_str} ##########\n"

    title += "-" * win_columns + "\n"

    print(title)

    return [time.time()]


def print_end(time_list: list[float]) -> None:
    """Append the current time to ``time_list`` and print an end banner.

    The banner shows the duration of the last step (time since the previous
    entry) and the total elapsed time (time since the first entry).

    Parameters
    ----------
    time_list : list of float
        Timing accumulator created by :func:`print_start`. Modified in place.

    Returns
    -------
    None
    """
    win_columns, _ = get_window_size()

    time_list.append(time.time())

    elapsed_time_str = (
        "step: " + yellow + elapsed2str(time_list[-1] - time_list[-2]) + rem_color
    )
    remaining_width = win_columns + len(yellow) + len(rem_color)
    title = f"{elapsed_time_str:>{remaining_width}}"

    title += "-" * win_columns + "\n"

    name = red + "END" + rem_color
    time_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    elapsed_total_str = (
        "elapsed: "
        + yellow
        + elapsed2str(time_list[-1] - time_list[0], large=True)
        + rem_color
    )
    remaining_width = (
        win_columns
        - len(time_str)
        - len(elapsed_total_str)
        - 23
        + len(red)
        + len(yellow)
        + 2 * len(rem_color)
    )
    title += f"##########{name:^{remaining_width}}{time_str}, {elapsed_total_str} ##########\n"

    title += "-" * win_columns + "\n"
    print(title)


def print_step(name: str, time_list: list[float]) -> None:
    """Append the current time to ``time_list`` and print an intermediate-step banner.

    The banner shows the duration of the step just finished (time since the
    previous entry) and the time elapsed since the first entry.

    Parameters
    ----------
    name : str
        Label of the step.
    time_list : list of float
        Timing accumulator created by :func:`print_start`. Modified in place.

    Returns
    -------
    None
    """
    win_columns, _ = get_window_size()

    time_list.append(time.time())

    elapsed_time_str = (
        "step: " + yellow + elapsed2str(time_list[-1] - time_list[-2]) + rem_color
    )
    remaining_width = win_columns + len(yellow) + len(rem_color)
    title = f"{elapsed_time_str:>{remaining_width}}"

    name = green + name + rem_color
    time_str = datetime.datetime.now().strftime("%H:%M:%S")
    elapsed_time_start_str = (
        yellow + elapsed2str(time_list[-1] - time_list[0], large=True) + rem_color
    )
    remaining_width = (
        win_columns
        - len(time_str)
        - len(elapsed_time_start_str)
        - 22
        + len(green)
        + 2 * len(rem_color)
        + len(yellow)
    )
    title += f"\n##########{name:^{remaining_width}}{time_str} {elapsed_time_start_str} ##########\n"

    print(title)


def elapsed2str(elapsed_time: float, large: bool = False) -> str:
    """Format a duration in seconds as a compact ``DDday HHh MM' SS"`` string.

    Leading fields that are zero are omitted, unless ``large`` forces the hours
    and minutes fields to always appear.

    Parameters
    ----------
    elapsed_time : float
        Duration in seconds.
    large : bool, optional
        If ``True``, always include the hours and minutes fields. Default is
        ``False``.

    Returns
    -------
    str
        The formatted duration.
    """
    s = elapsed_time % 60

    m = (elapsed_time - s) // 60

    h = m // 60
    m = int(m % 60)

    d = int(h // 24)
    h = int(h % 24)

    time_str = ""
    if d > 0:
        time_str += f"{d:02d}day" + ("s " if d > 1 else " ")
    if h > 0 or large:
        time_str += f"{h:02d}h"
    if m > 0 or large:
        time_str += f"{m:02d}'"
    time_str += f'{s:02.0f}"'
    return time_str


def least_squares(a, b, w=None, absolute_sigma=True):
    """Solve a weighted linear least-squares problem ``a @ x = b``.

    Inputs are coerced to contiguous ``float64`` arrays and the solution is
    computed by a Numba-compiled normal-equations solver.

    Parameters
    ----------
    a : array_like
        Design matrix of shape ``(n_obs, n_param)``.
    b : array_like
        Observation vector/matrix of shape ``(n_obs, ...)``.
    w : array_like or None, optional
        Per-observation weights (1-D, length ``n_obs``), used as the diagonal
        of the weight matrix. When ``None`` or summing to zero, unit weights are
        used. Default is ``None``.
    absolute_sigma : bool, optional
        If ``True``, the parameter covariance is taken as ``inv(aᵀ w a)`` (the
        weights are treated as ``1 / sigma ** 2``). If ``False``, that matrix is
        scaled by the reduced chi-square estimated from the residuals. Default
        is ``True``.

    Returns
    -------
    x : numpy.ndarray
        Estimated parameters.
    x_sigma : numpy.ndarray
        1-sigma uncertainties on ``x`` (square root of the covariance
        diagonal).
    x_covariance : numpy.ndarray
        Parameter covariance matrix.
    """
    # Avoid unnecessary conversions - only convert if needed
    if not isinstance(a, np.ndarray) or a.dtype != np.float64:
        a = np.asarray(a, dtype=np.float64)
    if not isinstance(b, np.ndarray) or b.dtype != np.float64:
        b = np.asarray(b, dtype=np.float64)
    a = np.ascontiguousarray(a)
    b = np.ascontiguousarray(b)

    # Handle weights: only convert and pass if valid
    if w is not None and (not isinstance(w, np.ndarray) or w.dtype != np.float64):
        w = np.asarray(w, dtype=np.float64)
    if w is None or w.sum() == 0:
        w = np.ones(a.shape[0])
    w = np.ascontiguousarray(np.diag(w))

    return _least_squares_numba(a, b, w, absolute_sigma)


@numba.njit()
def _least_squares_numba(a, b, w=None, absolute_sigma=True):
    nb_obs = a.shape[0]
    nb_param = a.shape[1]

    a_t_p = np.ascontiguousarray(a.T @ w)
    k_inv = np.linalg.inv(a_t_p @ a)
    n = a_t_p @ b
    x = k_inv @ n

    v = b - (a @ x)
    if absolute_sigma:
        # With absolute weights (w = 1/sigma^2), keep covariance scale from data sigmas.
        x_covariance = k_inv
    else:
        if nb_obs <= nb_param:
            sigma_2 = np.inf
        else:
            sigma_2 = 1 / (nb_obs - nb_param) * np.sum(w @ v**2)
        x_covariance = sigma_2 * k_inv
    x_sigma = np.sqrt(np.diag(x_covariance))

    return x, x_sigma, x_covariance
