"""Utilities: data download, colormaps, dates, least squares, M-SSA backends."""

from .cmap import cmap2cpt_linear, large_cmap, narrow_cmap
from .download import download_data
from .monte_carlo import (
    UncertaintyMethod,
    propagate_uncertainty_mc,
    resolve_uncertainty_method,
    validate_uncertainty_method,
)
from .utils_fct import (
    _mssa_inner,
    _mssa_inner_batch,
    available_cpus,
    date_datetime2decimal_year,
    date_decimal_year2datetime,
    date_middle_month,
    date_yyyymmdd2datetime,
    least_squares,
    list_date2list_periods,
    list_date2periods_str,
    list_periods2periods_str,
    multiprocessing_context,
    read_solutions_ini,
    ts_fill_with_nan,
    worker_multi_args,
    worker_multi_args_no_return,
)

__all__ = [
    "cmap2cpt_linear",
    "large_cmap",
    "narrow_cmap",
    "download_data",
    "available_cpus",
    "date_datetime2decimal_year",
    "date_decimal_year2datetime",
    "date_middle_month",
    "date_yyyymmdd2datetime",
    "list_date2list_periods",
    "list_date2periods_str",
    "list_periods2periods_str",
    "multiprocessing_context",
    "ts_fill_with_nan",
    "worker_multi_args",
    "read_solutions_ini",
    "least_squares",
    "worker_multi_args_no_return",
    "_mssa_inner",
    "_mssa_inner_batch",
    "propagate_uncertainty_mc",
    "resolve_uncertainty_method",
    "UncertaintyMethod",
    "validate_uncertainty_method",
]
