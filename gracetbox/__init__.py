"""gracetbox: a Python toolbox for GRACE / GRACE-FO gravity field data.

The package reads Level-2 spherical-harmonic (SH) solutions, organises them in
time-series collections, applies the usual corrections (TN-13 degree-1,
TN-14 C20/C30, GIA) and filters (DDK, Lobe-Edge, Gaussian), converts them to
equivalent water height (EWH) grids and propagates their uncertainties.

It implements the processing of the GRACE/-FO M-SSA solution of Gauer et al.
(2023): DDK7 decorrelation and Lobe-Edge (LE) filtering of the SH solutions
of several processing centres, temporal gap filling of the EWH time series by
iterative Multichannel Singular Spectrum Analysis (M-SSA), then
spatio-temporal M-SSA filtering of each EWH time series with its
same-latitude neighbours.

The main entry points are exposed at the top level and loaded lazily:

- :class:`GRACESHFile`: a single Level-2 SH solution file;
- :class:`GRACECollectionSH`: a time series of SH solutions;
- :class:`GRACECollectionGrid`: a time series of gridded EWH fields;
- :func:`grace_grid2mean`: the mean of several gridded collections.

Sub-packages: :mod:`~gracetbox.analysis`, :mod:`~gracetbox.correction`,
:mod:`~gracetbox.grid`, :mod:`~gracetbox.plot`, :mod:`~gracetbox.processing`,
:mod:`~gracetbox.sh` and :mod:`~gracetbox.utils`.
"""

import importlib
import importlib.metadata
import os
from typing import TYPE_CHECKING

from tqdm.std import tqdm

tqdm.monitor_interval = 0


def _read_version() -> str:
    """Read the package version.

    The single source of truth is the repository-root ``VERSION`` file (also
    read by ``pyproject.toml``, the CI workflows and the Sphinx build).
    Reading it directly, when present, keeps ``__version__`` in sync with a
    live edit to that file without reinstalling -- but that file only exists
    next to an editable/source checkout. When running from an installed
    distribution with no repository around it, fall back to the version
    recorded in the installed metadata.
    """
    root_version_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "VERSION"
    )
    if os.path.isfile(root_version_file):
        with open(root_version_file) as version_file:
            return version_file.read().strip()
    try:
        return importlib.metadata.version("gracetbox")
    except importlib.metadata.PackageNotFoundError:
        return "0+unknown"


# Version of the gracetbox package
__version__ = _read_version()

_LAZY_SYMBOLS = {
    "GRACESHFile": (".grace_sh_file", "GRACESHFile"),
    "GRACECollection": (".grace_collection", "GRACECollection"),
    "GRACECollectionSH": (".grace_collection_sh", "GRACECollectionSH"),
    "GRACECollectionGrid": (".grace_collection_grid", "GRACECollectionGrid"),
    "grace_grid2mean": (".grace_collection_grid", "grace_grid2mean"),
}

_LAZY_MODULES = {
    "analysis",
    "correction",
    "grid",
    "plot",
    "processing",
    "sh",
    "utils",
    "config",
}

if TYPE_CHECKING:
    from . import analysis, config, correction, grid, plot, processing, sh, utils
    from .grace_collection import GRACECollection
    from .grace_collection_grid import GRACECollectionGrid, grace_grid2mean
    from .grace_collection_sh import GRACECollectionSH
    from .grace_sh_file import GRACESHFile


def __getattr__(name):
    if name in _LAZY_SYMBOLS:
        module_name, attr_name = _LAZY_SYMBOLS[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value

    if name in _LAZY_MODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "GRACESHFile",
    "GRACECollection",
    "GRACECollectionSH",
    "GRACECollectionGrid",
    "grace_grid2mean",
    "analysis",
    "correction",
    "grid",
    "plot",
    "processing",
    "sh",
    "utils",
    "config",
]
