import os
import time

import numpy as np

from gracetbox import GRACECollectionSH
from gracetbox.processing.filter import apply_ddk_filter
from gracetbox.sh import ewh_sh2ewh_grid
from gracetbox.utils import propagate_uncertainty_mc

here_dir = os.path.dirname(os.path.abspath(__file__))


def _load_real_collection() -> GRACECollectionSH:
    root = os.path.join(here_dir, "data", "GRACE-FO CSR RL06.2")
    collection = GRACECollectionSH(root)
    assert len(collection.data) > 0
    return collection


def test_ddk_filter_runtime_increases_with_nmc_on_real_data() -> None:
    """Check that the DDK filter runtime grows with the number of Monte Carlo realisations on a real collection subset (timing-based, sensitive to machine load)."""
    collection = _load_real_collection()
    subset = collection.copy()
    subset.data = collection.data.loc[collection.date[:3]].copy()
    subset.update()

    timings = []
    for n_mc in (16, 64, 256):
        start = time.perf_counter()
        apply_ddk_filter(subset, ddk_filter_level=5, n_mc=n_mc, uncertainty_method="mc")
        timings.append(time.perf_counter() - start)

    assert timings[0] > 0.0
    assert timings[1] > timings[0]
    assert timings[2] > timings[1]


def test_ewh_grid_uses_analytical_uncertainty_on_real_data() -> None:
    """Check that ewh_sh2ewh_grid produces a non-negative sigma_ewh grid matching the ewh shape on real data."""
    collection = _load_real_collection()
    data = collection[collection.date[0]].data
    result = ewh_sh2ewh_grid(data, interval=1.0)

    assert result.sigma_ewh.shape == result.ewh.shape
    assert np.all(result.sigma_ewh.values >= 0.0)
    assert np.any(result.sigma_ewh.values > 0.0)


def test_propagate_uncertainty_mc_matches_numpy_std() -> None:
    """Check that propagate_uncertainty_mc reproduces the plain NumPy standard deviation of the transformed samples for a fixed seed."""
    mean = np.array([[1.0, 2.0], [3.0, 4.0]])
    sigma = np.array([[0.5, 0.25], [0.1, 0.2]])

    actual = propagate_uncertainty_mc(
        mean,
        sigma,
        n_mc=16,
        transform=lambda x: x**2,
        rng=np.random.default_rng(1234),
    )
    rng = np.random.default_rng(1234)
    samples = np.asarray(
        [(mean + rng.normal(loc=0.0, scale=sigma)) ** 2 for _ in range(16)]
    )
    expected = np.std(samples, axis=0)

    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_propagate_uncertainty_mc_adaptive_stops_after_extra_iterations() -> None:
    """Check that adaptive propagate_uncertainty_mc (n_mc=None) stops the expected number of iterations after convergence plus the extra iterations."""
    calls = 0

    def transform(sample: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return sample * 0.0

    propagate_uncertainty_mc(
        np.ones(2),
        np.ones(2),
        n_mc=None,
        transform=transform,
        rng=np.random.default_rng(1234),
        max_iterations=500,
        convergence_window=3,
        extra_iterations=20,
    )

    assert calls == 26


def test_propagate_uncertainty_mc_adaptive_respects_maximum() -> None:
    """Check that adaptive propagate_uncertainty_mc never exceeds max_iterations transform calls."""
    calls = 0

    def transform(sample: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return sample * (1.0 + calls)

    propagate_uncertainty_mc(
        np.ones(2),
        np.ones(2),
        n_mc=None,
        transform=transform,
        rng=np.random.default_rng(1234),
        max_iterations=10,
        convergence_window=3,
        extra_iterations=20,
    )

    assert calls == 10
