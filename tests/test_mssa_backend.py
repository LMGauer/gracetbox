import importlib.util

import numpy as np
import pytest

from gracetbox.utils import utils_fct
from gracetbox.utils.mssa_backend import (
    get_torch_accelerator_info,
    mssa_reconstruct_numpy,
    mssa_reconstruct_torch,
    select_backend,
)


def _synthetic_centered_data(t: int = 24, k: int = 3) -> np.ndarray:
    x = np.linspace(0.0, 1.0, t, dtype=np.float64)
    data = np.empty((t, k), dtype=np.float64)
    for idx in range(k):
        phase = 0.17 * (idx + 1)
        data[:, idx] = (
            0.5 * np.sin(2.0 * np.pi * (x * 4.0 + phase))
            + 0.2 * np.cos(2.0 * np.pi * (x * 7.0 + 0.5 * phase))
            + 0.1 * x
        )
    data -= data.mean(axis=0)
    data /= data.std(axis=0)
    return data


def test_mssa_reconstruct_numpy_shapes_and_component_sum() -> None:
    """Check the output shapes of mssa_reconstruct_numpy and that the reconstructed series equals the sum of its components."""
    data = _synthetic_centered_data()

    reconstructed = mssa_reconstruct_numpy(data, window_size=8, n_components=2)
    components, singular_values = mssa_reconstruct_numpy(
        data,
        window_size=8,
        n_components=2,
        return_components=True,
    )

    assert reconstructed.shape == (3, 24)
    assert components.shape == (3, 24, 2)
    assert singular_values.shape == (2,)
    assert np.allclose(reconstructed, components.sum(axis=2), atol=1e-10)


def test_mssa_reconstruct_torch_falls_back_to_numpy_when_torch_missing(
    monkeypatch,
) -> None:
    """Check that mssa_reconstruct_torch returns the NumPy result when torch cannot be imported."""
    data = _synthetic_centered_data()

    from gracetbox.utils import mssa_backend

    monkeypatch.setattr(mssa_backend, "_try_import_torch", lambda: None)

    reconstructed_torch = mssa_reconstruct_torch(data, window_size=8, n_components=2)
    reconstructed_numpy = mssa_reconstruct_numpy(data, window_size=8, n_components=2)

    assert np.allclose(reconstructed_torch, reconstructed_numpy, atol=1e-10)


def test_select_backend_auto_prefers_numpy_without_accelerator(monkeypatch) -> None:
    """Check that select_backend('auto') resolves to 'numpy' when no GPU accelerator is available."""

    class DummyCuda:
        @staticmethod
        def is_available() -> bool:
            return False

    class DummyTorch:
        cuda = DummyCuda()

    from gracetbox.utils import mssa_backend

    monkeypatch.setattr(mssa_backend, "_try_import_torch", lambda: DummyTorch())

    assert select_backend("auto") == "numpy"


def test_select_backend_auto_prefers_torch_with_accelerator(monkeypatch) -> None:
    """Check that select_backend('auto') resolves to 'torch_gpu' when a CUDA accelerator is available."""

    class DummyCuda:
        @staticmethod
        def is_available() -> bool:
            return True

    class DummyTorch:
        cuda = DummyCuda()

    from gracetbox.utils import mssa_backend

    monkeypatch.setattr(mssa_backend, "_try_import_torch", lambda: DummyTorch())

    assert select_backend("auto") == "torch_gpu"


def test_select_backend_warns_and_falls_back_when_torch_cpu_missing(
    monkeypatch,
) -> None:
    """Check that select_backend('torch_cpu') warns and falls back to 'numpy' when torch is not installed."""
    from gracetbox.utils import mssa_backend

    monkeypatch.setattr(mssa_backend, "_try_import_torch", lambda: None)

    with pytest.warns(RuntimeWarning, match="torch_cpu.*not installed"):
        assert select_backend("torch_cpu") == "numpy"


def test_select_backend_warns_and_falls_back_when_pymssa_missing(monkeypatch) -> None:
    """Check that select_backend('pymssa') warns and falls back to 'numpy' when pymssa is not installed."""
    from gracetbox.utils import mssa_backend

    monkeypatch.setattr(mssa_backend, "_try_import_pymssa", lambda: None)

    with pytest.warns(RuntimeWarning, match="pymssa.*not installed"):
        assert select_backend("pymssa") == "numpy"


def test_get_torch_accelerator_info_without_torch(monkeypatch) -> None:
    """Check the dictionary returned by get_torch_accelerator_info when torch is not installed."""
    from gracetbox.utils import mssa_backend

    monkeypatch.setattr(mssa_backend, "_try_import_torch", lambda: None)

    info = get_torch_accelerator_info()

    assert info["torch_installed"] is False
    assert info["accelerator_available"] is False
    assert info["device"] is None
    assert info["device_name"] is None


def test_available_cpus_respects_env_cap(monkeypatch) -> None:
    """Check that available_cpus caps the worker count at GRACETBOX_MAX_CPUS."""
    monkeypatch.setenv("GRACETBOX_MAX_CPUS", "2")
    monkeypatch.setattr(utils_fct.os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})

    assert utils_fct.available_cpus() == 2


def test_mssa_inner_uses_env_backend_override(monkeypatch) -> None:
    """Check that _mssa_inner honours the GRACETBOX_MSSA_BACKEND environment variable and skips torch auto-detection."""
    data = _synthetic_centered_data(t=18, k=2)

    called = {"backend": None}

    def fake_numpy(data_centered, window_size, n_components, return_components=False):
        called["backend"] = "numpy"
        assert data_centered.shape == (18, 2)
        assert window_size == 6
        assert n_components == 2
        return np.zeros((2, 18), dtype=np.float64)

    def fake_try_import_torch():
        raise AssertionError(
            "torch auto-detection should not run when env backend override is set"
        )

    from gracetbox.utils import mssa_backend

    monkeypatch.setenv("GRACETBOX_MSSA_BACKEND", "numpy")
    monkeypatch.setattr(utils_fct, "mssa_reconstruct_numpy", fake_numpy)
    monkeypatch.setattr(mssa_backend, "_try_import_torch", fake_try_import_torch)

    reconstructed = utils_fct._mssa_inner(
        data, window_size=6, n_components=2, backend="auto"
    )

    assert called["backend"] == "numpy"
    assert reconstructed.shape == (2, 18)


def test_mssa_inner_returns_components_and_singular_values(monkeypatch) -> None:
    """Check that _mssa_inner forwards return_components=True and passes through the components and singular values."""
    data = _synthetic_centered_data(t=18, k=2)

    def fake_numpy(
        data_centered, window_size=None, n_components=None, return_components=False
    ):
        assert return_components is True
        assert data_centered.shape == (18, 2)
        assert window_size == 6
        assert n_components == 2
        components = np.ones((2, 18, 2), dtype=np.float64)
        singular_values = np.array([3.0, 1.5], dtype=np.float64)
        return components, singular_values

    monkeypatch.setattr(utils_fct, "mssa_reconstruct_numpy", fake_numpy)

    components, singular_values = utils_fct._mssa_inner(
        data,
        window_size=6,
        n_components=2,
        return_components=True,
        backend="numpy",
    )

    assert components.shape == (2, 18, 2)
    assert singular_values.shape == (2,)


def test_installed_mssa_backends_produce_valid_results() -> None:
    """Exercise every MSSA backend available in the current environment."""
    data = _synthetic_centered_data(t=32, k=4)
    data_list = [data, np.roll(data, shift=1, axis=0)]
    backends = ["numpy"]

    if importlib.util.find_spec("pymssa") is not None:
        backends.append("pymssa")

    if importlib.util.find_spec("torch") is not None:
        backends.append("torch_cpu")
        import torch

        if torch.cuda.is_available():
            backends.append("torch_gpu")

    expected_shape = (4, 32, 3)
    for backend in backends:
        results = utils_fct._mssa_inner_batch(
            data_list,
            window_size=8,
            n_components=3,
            return_components=True,
            backend=backend,
        )
        reconstructions = utils_fct._mssa_inner_batch(
            data_list,
            window_size=8,
            n_components=3,
            return_components=False,
            backend=backend,
        )

        assert len(results) == len(data_list)
        assert len(reconstructions) == len(data_list)
        for (components, singular_values), reconstruction in zip(
            results, reconstructions, strict=False
        ):
            assert components.shape == expected_shape
            assert singular_values.shape[0] >= 3
            assert np.isfinite(components).all()
            assert np.isfinite(singular_values[:3]).all()
            assert np.allclose(
                components.sum(axis=2),
                reconstruction,
                atol=1e-8,
                rtol=1e-6,
            )


def test_mssa_inner_matches_mssa_inner_batch_for_installed_backends() -> None:
    """Ensure scalar and batch APIs produce the same result per backend."""
    data = _synthetic_centered_data(t=32, k=4)
    backends = ["numpy"]

    if importlib.util.find_spec("pymssa") is not None:
        backends.append("pymssa")

    if importlib.util.find_spec("torch") is not None:
        backends.append("torch_cpu")
        import torch

        if torch.cuda.is_available():
            backends.append("torch_gpu")

    for backend in backends:
        scalar_reconstruction = utils_fct._mssa_inner(
            data,
            window_size=8,
            n_components=3,
            backend=backend,
        )
        batch_reconstruction = utils_fct._mssa_inner_batch(
            [data],
            window_size=8,
            n_components=3,
            backend=backend,
        )[0]
        assert np.allclose(
            scalar_reconstruction,
            batch_reconstruction,
            atol=1e-8,
            rtol=1e-6,
        )

        scalar_components, scalar_singular_values = utils_fct._mssa_inner(
            data,
            window_size=8,
            n_components=3,
            return_components=True,
            backend=backend,
        )
        batch_components, batch_singular_values = utils_fct._mssa_inner_batch(
            [data],
            window_size=8,
            n_components=3,
            return_components=True,
            backend=backend,
        )[0]

        aligned_batch_components = batch_components.copy()
        for component in range(3):
            if (
                np.sum(
                    scalar_components[..., component]
                    * aligned_batch_components[..., component]
                )
                < 0
            ):
                aligned_batch_components[..., component] *= -1

        assert np.allclose(
            scalar_components,
            aligned_batch_components,
            atol=1e-8,
            rtol=1e-6,
        )
        assert np.allclose(
            np.asarray(scalar_singular_values)[:3],
            np.asarray(batch_singular_values)[:3],
            atol=1e-8,
            rtol=1e-6,
        )


def test_mssa_inner_handles_constant_series() -> None:
    """Check that _mssa_inner and _mssa_inner_batch stay finite and agree when one input channel is constant."""
    data = _synthetic_centered_data(t=24, k=3)
    data[:, 0] = 2.5

    scalar = utils_fct._mssa_inner(
        data,
        window_size=8,
        n_components=2,
        backend="numpy",
    )
    batch = utils_fct._mssa_inner_batch(
        [data],
        window_size=8,
        n_components=2,
        backend="numpy",
    )[0]

    assert np.isfinite(scalar).all()
    assert np.isfinite(batch).all()
    assert np.allclose(scalar, batch, atol=1e-10, rtol=1e-8)
    assert np.allclose(scalar[0], 2.5, atol=1e-10)


def test_mssa_numpy_supports_default_window_and_rank_clipping() -> None:
    """Check that mssa_reconstruct_numpy accepts window_size=None and clips n_components to the available rank."""
    data = _synthetic_centered_data(t=24, k=3)

    reconstructed = mssa_reconstruct_numpy(data, window_size=None, n_components=10)
    components, singular_values = mssa_reconstruct_numpy(
        data,
        window_size=None,
        n_components=10,
        return_components=True,
    )

    assert reconstructed.shape == (3, 24)
    assert components.shape[:2] == (3, 24)
    assert components.shape[2] == singular_values.shape[0]
    assert components.shape[2] <= 10
    assert np.isfinite(reconstructed).all()


def test_mssa_numpy_rejects_invalid_window() -> None:
    """Check that mssa_reconstruct_numpy raises ValueError for a window_size outside [2, T // 2]."""
    data = _synthetic_centered_data(t=24, k=3)

    with pytest.raises(ValueError, match="window_size"):
        mssa_reconstruct_numpy(data, window_size=13, n_components=2)

    with pytest.raises(ValueError, match="window_size"):
        mssa_reconstruct_numpy(data, window_size=1, n_components=2)


def test_mssa_numpy_is_deterministic() -> None:
    """Check that two successive mssa_reconstruct_numpy calls on the same input give identical arrays."""
    data = _synthetic_centered_data(t=24, k=3)

    first = mssa_reconstruct_numpy(data, window_size=8, n_components=2)
    second = mssa_reconstruct_numpy(data, window_size=8, n_components=2)

    assert np.array_equal(first, second)
