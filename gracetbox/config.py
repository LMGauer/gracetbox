"""Package-wide paths.

Defines the user cache directory (created on import) and the locations of the
data files shipped with the package: DDK and LE filter kernels, load Love
numbers and the ocean mask.
"""

import os

from platformdirs import user_cache_dir

here_dir = os.path.dirname(os.path.abspath(__file__))
example_dir = os.path.join(os.path.dirname(here_dir), "examples")

cache_dir = user_cache_dir(appname="gracetbox", appauthor="LMGauer", ensure_exists=True)
os.makedirs(cache_dir, exist_ok=True)

_apply_ddk_filter_dir = os.path.join(here_dir, "processing", "filter", "kernels", "DDK")
_apply_ddk_filter_file = os.path.join(_apply_ddk_filter_dir, "DDK{:1d}.ddk")
_LE_filter_dir = os.path.join(here_dir, "processing", "filter", "kernels", "LE")
_LE_filter_file = os.path.join(_LE_filter_dir, "coefficients_LE_FILTER_DDK{:1d}.coef")
_Love_number_file = os.path.join(here_dir, "data", "Load_Love2_CF.dat")
_ocean_grid_file = os.path.join(
    here_dir, "data", "ocean_0.2_1000km_45N_45S_no_earthquakes.csv"
)
