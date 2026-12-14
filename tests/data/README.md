# Test data

`GRACE-FO CSR RL06.2/` holds 66 monthly GRACE-FO Level-2 GSM solutions
(June 2018 to February 2024, degree and order 96) used by the test suite and
the quick start.

- Producer: University of Texas at Austin, Center for Space Research (UT CSR)
- Distributor: NASA Physical Oceanography Distributed Active Archive Center
  (PO.DAAC)
- Dataset: GRACE-FO Level-2 Monthly Geopotential Spherical Harmonics CSR
  Release 6.2, <https://doi.org/10.5067/GFL20-MC062>
- Licence: NASA Earth Science Data and Information Policy (open data, no
  restriction on use),
  <https://science.nasa.gov/earth-science/earth-science-data/data-information-policy>

The files are redistributed unchanged. GRACE-FO is a joint mission of NASA
and the GFZ German Research Centre for Geosciences. When using these data,
cite the dataset DOI above (see <https://podaac.jpl.nasa.gov/CitingPODAAC>).

The complete and up-to-date series can be downloaded from PO.DAAC (a free
NASA Earthdata account is required), for example with `podaac-data-subscriber`
(the collection also holds the GAA, GAB, GAC and GAD products; keep the
`GSM-2_*` files):

```bash
podaac-data-subscriber -c GRACEFO_L2_CSR_MONTHLY_0062 -d "GRACE-FO CSR RL06.2" --start-date 2018-06-01T00:00:00Z
```
