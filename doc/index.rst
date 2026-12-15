gracetbox
=========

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

Main features:

- reading of Level-2 GSM / GAA / GAB / GAC / GAD solutions (CSR, GFZ, JPL,
  ITSG, ...) into time-series collections;
- replacement of low degrees (TN-13, TN-14) and GIA correction;
- DDK, Lobe-Edge (LE) and Gaussian filtering in the SH domain, spatio-temporal
  M-SSA filtering of EWH grids;
- gap filling of missing months (least-squares parametric model or iterative
  M-SSA with outlier detection);
- spherical harmonics ↔ grid conversions, with analytical, linearised or
  Monte Carlo uncertainty propagation;
- polynomial and seasonal modelling, maps and time-series plots.

If you use gracetbox, please cite Gauer, L.-M., Chanard, K., & Fleitout, L.
(2023). Data-driven gap filling and spatio-temporal filtering of the GRACE and
GRACE-FO records. Journal of Geophysical Research: Solid Earth, 128,
e2022JB025561. https://doi.org/10.1029/2022JB025561, and the software:
Gauer, L.-M., Chanard, K., & Fleitout, L. (2026). gracetbox (Version 1.0.0)
[Software]. Zenodo. https://doi.org/10.5281/zenodo.25217300

.. toctree::
   :maxdepth: 2
   :caption: User guide

   installation
   quickstart
   configuration

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
