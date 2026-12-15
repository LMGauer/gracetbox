# gracetbox

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25217299.svg)](https://doi.org/10.5281/zenodo.25217299)

**gracetbox** is a Python toolbox for GRACE and GRACE-FO gravity field data.
It reads Level-2 spherical-harmonic (SH) solutions, applies the usual
corrections and filters, converts them to equivalent water height (EWH) grids
and propagates their uncertainties.

It implements the processing of the GRACE/-FO M-SSA solution
(Gauer et al., 2023): DDK7 decorrelation and Lobe-Edge (LE) filtering of the
Level-2 solutions of several processing centres, temporal gap filling and
outlier replacement by iterative Multichannel Singular Spectrum Analysis
(M-SSA) on the EWH time series of all the centres, then spatio-temporal M-SSA
filtering of each EWH time series with its same-latitude neighbours to reduce
the residual North-South stripes.

- Reading of Level-2 GSM / GAA / GAB / GAC / GAD solutions (CSR, GFZ, JPL,
  ITSG, ...) into time-series collections
- Replacement of low degrees (TN-13, TN-14) and GIA correction
- DDK, Lobe-Edge (LE) and Gaussian filtering in the SH domain, spatio-temporal
  M-SSA filtering of EWH grids, with CPU and GPU (PyTorch) M-SSA backends
- Gap filling of missing months (least-squares parametric model or iterative
  M-SSA with outlier detection)
- Spherical harmonics ↔ grid conversions with analytical, linearised or
  Monte Carlo uncertainty propagation
- Polynomial and seasonal modelling, maps and time-series plots

gracetbox is the processing library behind
[gracemb](https://github.com/LMGauer/gracemb), which computes regional mass
balances with the MILLS leakage correction.

## Installation

gracetbox is installed in a [conda](https://conda-forge.org/download/)
environment, because some of its dependencies (`lenapy`, `pyshtools`) are
distributed through conda-forge.

```bash
git clone https://github.com/LMGauer/gracetbox.git
cd gracetbox
conda env create -f environment.yml
conda activate gracetbox
python -m pip install --no-deps .
```

Check the installation:

```bash
python -c "import gracetbox; print(gracetbox.__version__)"
```

Optional features need extra conda-forge packages: `cartopy` and/or `pygmt`
for maps, `podaac-data-subscriber` for downloads from PO.DAAC, `pytorch` for
the GPU M-SSA backend. See the
[installation guide](https://lmgauer.github.io/gracetbox/installation.html).

## Quick start

```python
from gracetbox import GRACECollectionSH
from gracetbox.correction import replace_low_degrees
from gracetbox.processing.filter import apply_ddk_filter


def main():
    # Read every Level-2 file of a directory as one time series
    sh = GRACECollectionSH("tests/data/GRACE-FO CSR RL06.2")

    # Degree 1, C20 and C30 from the technical notes TN-13 and TN-14
    sh = replace_low_degrees(sh)
    sh.remove_mean()

    # Decorrelation filter, then spherical harmonics -> 1° grids
    sh = apply_ddk_filter(sh, ddk_filter_level=5)
    grid = sh.to_grid(interval=1.0)

    print(grid)  # metadata, processing history and data
    grid.to_pickle("GRACE-FO_CSR_DDK5.pkl")


if __name__ == "__main__":
    main()
```

The heavy steps run in parallel with the `spawn` start method: protect the
entry point of your scripts with `if __name__ == "__main__":`.

For faster runs during development, use the linearised uncertainty
propagation:

```bash
export GRACETBOX_UNCERTAINTY_METHOD=approx
```

The `examples` directory holds the complete processing chains (GSM with DDK
or M-SSA filtering, GAB dealiasing products, data update).

The quick start reads the GRACE-FO CSR RL06.2 Level-2 solutions bundled with
the tests (NASA PO.DAAC, <https://doi.org/10.5067/GFL20-MC062>, open data);
see [`tests/data/README.md`](tests/data/README.md) for their source, licence
and how to download the complete series.

## Documentation

The documentation is built with Sphinx:

```bash
conda install -c conda-forge sphinx sphinx_rtd_theme
sphinx-build -b html doc doc/_build/html
```

and published at <https://lmgauer.github.io/gracetbox/>. It covers the
installation, a quick start, the configuration (environment variables, M-SSA
backends, GPU setup) and the API reference.

## Development

```bash
conda env create -f environment-dev.yaml
conda activate gracetbox-dev
python -m pip install --no-deps -e .
pytest tests/
ruff format --check gracetbox tests
ruff check gracetbox tests
```

## Citation

If you use gracetbox, please cite:

> Gauer, L.-M., Chanard, K., & Fleitout, L. (2023). Data-driven gap filling
> and spatio-temporal filtering of the GRACE and GRACE-FO records. Journal of
> Geophysical Research: Solid Earth, 128, e2022JB025561.
> <https://doi.org/10.1029/2022JB025561>

and, to refer to the software itself:

> Gauer, L.-M., Chanard, K., & Fleitout, L. (2026). gracetbox (Version 1.0.0)
> [Software]. Zenodo. <https://doi.org/10.5281/zenodo.25217300>

This DOI identifies version 1.0.0; the DOI
[10.5281/zenodo.25217299](https://doi.org/10.5281/zenodo.25217299) always
resolves to the latest version.

## License

gracetbox is distributed under the
[GNU General Public License v3.0 or later](LICENSE).
