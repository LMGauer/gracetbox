import datetime

import numpy as np
import pandas as pda

from gracetbox.processing.filter import apply_gaussian_filter, gaussian_filter


def _explicit_sh_dataframe() -> pda.DataFrame:
    """A small, fully explicit degree 0-2 coefficient table for one epoch."""
    date = datetime.date(2020, 1, 15)
    index = pda.MultiIndex.from_tuples(
        [
            (date, 0, 0),
            (date, 1, 0),
            (date, 1, 1),
            (date, 2, 0),
            (date, 2, 1),
            (date, 2, 2),
        ],
        names=["date", "degree", "order"],
    )
    return pda.DataFrame(
        {
            "C": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "S": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            "sigma_C": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "sigma_S": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
        },
        index=index,
    )


def test_apply_gaussian_filter_scales_sh_coefficients(make_sh_collection) -> None:
    """Each coefficient is multiplied by its degree-dependent Gaussian weight, each sigma by the absolute weight."""
    data = _explicit_sh_dataframe()
    collection = make_sh_collection(data=data)

    filtered = apply_gaussian_filter(collection, r=300.0)

    degrees = data.index.get_level_values("degree").to_numpy()
    weights = gaussian_filter(300.0, int(degrees.max()))[degrees]

    np.testing.assert_allclose(
        filtered.data["C"].to_numpy(),
        data["C"].to_numpy() * weights,
        rtol=1e-7,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        filtered.data["S"].to_numpy(),
        data["S"].to_numpy() * weights,
        rtol=1e-7,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        filtered.data["sigma_C"].to_numpy(),
        data["sigma_C"].to_numpy() * np.abs(weights),
        rtol=1e-7,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        filtered.data["sigma_S"].to_numpy(),
        data["sigma_S"].to_numpy() * np.abs(weights),
        rtol=1e-7,
        atol=1e-9,
    )


def test_apply_gaussian_filter_drops_coefficients_above_lmax(
    make_sh_collection,
) -> None:
    """With ``lmax=1`` every coefficient of degree 2 is removed from the result."""
    data = _explicit_sh_dataframe()
    collection = make_sh_collection(data=data)

    filtered = apply_gaussian_filter(collection, r=300.0, lmax=1)

    kept_degrees = filtered.data.index.get_level_values("degree")
    assert kept_degrees.max() == 1
    assert list(kept_degrees) == [0, 1, 1]
    assert len(filtered.data) == 3
