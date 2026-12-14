Quick start
===========

The example below reads monthly GRACE-FO solutions, replaces the low
degrees, applies a DDK5 filter and converts the coefficients to
equivalent water height (EWH) grids. It runs on the solutions shipped with the
test suite (``tests/data``).

.. code-block:: python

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

.. important::

   The heavy steps run in parallel with the ``spawn`` start method. A
   script must therefore protect its entry point with
   ``if __name__ == "__main__":``, as above. Notebooks are not affected.

Collections
-----------

The two main objects are:

- :class:`gracetbox.GRACECollectionSH`: spherical-harmonic coefficients in
  a :class:`pandas.DataFrame` indexed by ``(date, degree, order)`` with
  columns ``C``, ``S``, ``sigma_C`` and ``sigma_S``;
- :class:`gracetbox.GRACECollectionGrid`: grids in an
  :class:`xarray.Dataset` with ``ewh`` and ``sigma_ewh`` variables (cm) on
  ``date``, ``lat`` and ``lon`` axes.

Both keep the metadata (missions, centres, releases) and the list of
processing steps applied, printed by ``print(collection)``. They support
``+`` and ``-`` (uncertainties are combined in quadrature) and date
slicing, e.g. ``grid[datetime.date(2019, 1, 1):]``.

Most processing functions accept a single collection or a list of
collections. Save and reload a collection with ``to_pickle`` /
``read_pickle``.

The GRACE/-FO M-SSA processing chain
------------------------------------

The GRACE/-FO M-SSA solution (Gauer et al., 2023) is produced from the
Level-2 solutions of several processing centres (CSR, GFZ, ITSG, JPL) in
four steps, implemented in
``examples/GSM_GRACE(-FO)_MSSA_processing_1d.py``:

1. Pre-processing of each SH solution: TN-13 degree-1 and TN-14 C20/C30
   coefficients (:func:`~gracetbox.correction.replace_low_degrees`),
   removal of the temporal mean, DDK7 decorrelation filter
   (:func:`~gracetbox.processing.filter.apply_ddk_filter`) followed by the
   complementary Lobe-Edge (LE) filter
   (:func:`~gracetbox.processing.filter.apply_le_filter`), and conversion to
   1° EWH grids.
2. Temporal gap filling with M-SSA, on the EWH time series of all the
   centres at once (:func:`~gracetbox.processing.interp.interp_mssa`):
   ordinary least-squares interpolation (third-order polynomial, annual and
   semi-annual terms), replacement of the outliers departing by more than
   3 standard deviations from the mean M-SSA reconstruction, then iterative
   M-SSA reconstruction of the missing months, with a window size of half
   the record length and 8 reconstructed components.
3. Average of the gap-filled solutions of the centres
   (:func:`~gracetbox.grace_grid2mean`).
4. Spatio-temporal filtering with M-SSA
   (:func:`~gracetbox.processing.filter.apply_mssa_filter`): each EWH time
   series is reconstructed jointly with 3 neighbouring time series on each
   side, at the same latitude and 2° apart, with a window size of 13 months
   and 8 reconstructed components, which removes the spatially uncorrelated
   residual North-South stripes.

The formal errors are then rescaled from the residual ocean variability
(:func:`~gracetbox.correction.scale_formal_error`) and a GIA correction can
be applied (:func:`~gracetbox.correction.correct_for_gia`).

Getting the data
----------------

:func:`gracetbox.utils.download_data` downloads the Level-2 products from
PO.DAAC (with the optional ``podaac-data-subscriber``) or from FTP and HTTP
servers, as described in an INI file. See
``examples/configuration_GSM.ini`` and ``examples/update_data.py``.

Examples
--------

The ``examples`` directory of the repository holds the complete processing
chains used to produce the published solutions: GSM processing with DDK or
M-SSA filtering, GAB (dealiasing) processing, data update and reports.
