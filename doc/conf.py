"""Sphinx configuration for the gracetbox documentation."""

import datetime
import os
import sys

_REPO_ROOT = os.path.abspath("..")
sys.path.insert(0, _REPO_ROOT)


def _read_version() -> str:
    """Read the package version from ``VERSION`` (single source of truth)."""
    version_file = os.path.join(_REPO_ROOT, "VERSION")
    try:
        with open(version_file) as fh:
            return fh.read().strip()
    except OSError:
        return "0.0.0"


# -- Project information -----------------------------------------------------

project = "gracetbox"
author = "Louis-Marie Gauer, Kristel Chanard and Luce Fleitout"
copyright = f"{datetime.date.today():%Y}, {author}"

release = _read_version()
# Short X.Y version.
version = ".".join(release.split(".")[:2])


# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
]

# Docstrings follow the NumPy style.
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
napoleon_preprocess_types = True

autodoc_default_options = {
    "member-order": "bysource",
}
autodoc_typehints = "description"

templates_path = ["_templates"]

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
]

# Optional dependencies that autodoc must not fail to import when building the
# documentation from a minimal environment.
autodoc_mock_imports = [
    "cartopy",
    "pygmt",
    "pymssa",
    "torch",
]


# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"

html_static_path = ["_static"]
