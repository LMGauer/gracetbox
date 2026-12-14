"""Compute backends for the M-SSA reconstruction.

``numpy`` is always available; ``torch_cpu`` and ``torch_gpu`` need PyTorch
and ``pymssa`` needs the optional pymssa package. ``"auto"`` selects
``torch_gpu`` when an accelerator is available, ``numpy`` otherwise.
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np

# A single value selects both the compute engine and the device: no separate device parameter.
MSSABackend = Literal["auto", "numpy", "torch_cpu", "torch_gpu", "pymssa"]


def _validate_inputs(
    data: np.ndarray, window_size: int | None, n_components: int
) -> tuple[int, int, int, int]:
    if data.ndim != 2:
        raise ValueError("data must have shape (T, K)")
    t, k = data.shape
    if t < 3:
        raise ValueError("data must contain at least 3 time steps")

    ws = t // 2 if window_size is None else int(window_size)
    if ws < 2 or ws > (t // 2):
        raise ValueError("window_size must be in [2, T//2]")

    n = t - ws + 1
    max_rank = min(k * ws, n)
    r = min(int(n_components), max_rank)
    if r < 1:
        raise ValueError("n_components must be >= 1")
    return t, k, ws, r


def _diagonal_averaging_np(hankel_like: np.ndarray) -> np.ndarray:
    h, n = hankel_like.shape
    t = h + n - 1
    out = np.zeros(t, dtype=hankel_like.dtype)
    cnt = np.zeros(t, dtype=np.int64)
    for i in range(h):
        for j in range(n):
            out[i + j] += hankel_like[i, j]
            cnt[i + j] += 1
    return out / cnt


def mssa_reconstruct_numpy(
    data_centered: np.ndarray,
    window_size: int | None,
    n_components: int,
    return_components: bool = False,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Reconstruct a multichannel time series with M-SSA using NumPy.

    The trajectory (block-Hankel) matrix of the centred input is formed,
    decomposed by SVD, truncated to ``n_components`` leading terms and mapped
    back to the time domain by diagonal averaging.

    Parameters
    ----------
    data_centered : numpy.ndarray
        Array of shape ``(T, K)`` with ``T`` time steps and ``K`` channels,
        already mean-centred.
    window_size : int or None
        Embedding window length. When ``None``, ``T // 2`` is used. Must lie in
        ``[2, T // 2]``.
    n_components : int
        Number of leading SVD components kept (clipped to the maximum
        available rank).
    return_components : bool, optional
        If ``True``, return the individual reconstructed components and the
        singular values. Default is ``False``.

    Returns
    -------
    numpy.ndarray
        Reconstructed array of shape ``(K, T)`` when ``return_components`` is
        ``False``.
    tuple of numpy.ndarray
        When ``return_components`` is ``True``, ``(components, singular_values)``
        with ``components`` of shape ``(K, T, R)`` and ``singular_values`` of
        shape ``(R,)``, ``R`` being the retained rank.
    """
    t, k, ws, r = _validate_inputs(data_centered, window_size, n_components)
    n = t - ws + 1

    trajectory = np.empty((k * ws, n), dtype=np.float64)
    for idx in range(k):
        col = np.asarray(data_centered[:, idx], dtype=np.float64)
        for i in range(ws):
            trajectory[idx * ws + i, :] = col[i : i + n]

    u, s, vt = np.linalg.svd(trajectory, full_matrices=False)
    u_r = u[:, :r]
    s_r = s[:r]
    vt_r = vt[:r, :]

    if not return_components:
        x_rank = (u_r * s_r) @ vt_r
        reconstructed = np.empty((k, t), dtype=np.float64)
        for idx in range(k):
            block = x_rank[idx * ws : (idx + 1) * ws, :]
            reconstructed[idx, :] = _diagonal_averaging_np(block)
        return reconstructed

    components = np.empty((k, t, r), dtype=np.float64)
    for comp in range(r):
        elem = s_r[comp] * np.outer(u_r[:, comp], vt_r[comp, :])
        for idx in range(k):
            block = elem[idx * ws : (idx + 1) * ws, :]
            components[idx, :, comp] = _diagonal_averaging_np(block)
    return components, s_r


def _try_import_torch():
    try:
        import torch  # type: ignore

        return torch
    except ModuleNotFoundError:
        return None


def get_torch_accelerator_info() -> dict[str, object]:
    """Report whether PyTorch and a CUDA accelerator are available.

    Returns
    -------
    dict
        Always contains ``"torch_installed"`` (bool),
        ``"accelerator_available"`` (bool), ``"device"`` (``"gpu"``, ``"cpu"``
        or ``None``) and ``"device_name"`` (str or ``None``). When PyTorch is
        installed, ``"cuda_version"`` and ``"hip_version"`` are also included.
    """
    torch = _try_import_torch()
    if torch is None:
        return {
            "torch_installed": False,
            "accelerator_available": False,
            "device": None,
            "device_name": None,
        }

    accelerator_available = bool(torch.cuda.is_available())
    device_name = None
    if accelerator_available and torch.cuda.device_count() > 0:
        device_name = torch.cuda.get_device_name(0)

    return {
        "torch_installed": True,
        "accelerator_available": accelerator_available,
        # User-facing label matches the 'torch_cpu'/'torch_gpu' backend vocabulary;
        # the actual torch device string (needed internally) is always 'cuda'.
        "device": "gpu" if accelerator_available else "cpu",
        "device_name": device_name,
        "cuda_version": getattr(torch.version, "cuda", None),
        "hip_version": getattr(torch.version, "hip", None),
    }


def _resolve_torch_device(torch, requested: str | None) -> str:
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _diagonal_averaging_torch_batch(hankel_like_batch, torch):
    """Vectorized diagonal averaging over a leading batch dimension.

    hankel_like_batch: (B, H, N) -> returns (B, T). Doing all B blocks in a
    single batched op avoids a Python-level loop over blocks.
    """
    b, h, n = hankel_like_batch.shape
    t = h + n - 1
    device = hankel_like_batch.device
    dtype = hankel_like_batch.dtype

    i = torch.arange(h, device=device, dtype=torch.long).view(-1, 1)
    j = torch.arange(n, device=device, dtype=torch.long).view(1, -1)
    idx = (i + j).reshape(-1)  # (H*N,)

    vals = hankel_like_batch.reshape(b, -1)  # (B, H*N)
    sums = torch.zeros(b, t, device=device, dtype=dtype)
    sums.scatter_add_(1, idx.unsqueeze(0).expand(b, -1), vals)

    cnt = torch.zeros(t, device=device, dtype=dtype)
    cnt.index_add_(0, idx, torch.ones(idx.shape[0], device=device, dtype=dtype))
    return sums / cnt.unsqueeze(0)


def mssa_reconstruct_torch(
    data_centered: np.ndarray,
    window_size: int | None,
    n_components: int,
    return_components: bool = False,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Reconstruct a multichannel time series with M-SSA using PyTorch.

    Same algorithm and outputs as :func:`mssa_reconstruct_numpy`, but the SVD
    and diagonal averaging run through PyTorch. Falls back to the NumPy
    implementation when PyTorch is not installed.

    Parameters
    ----------
    data_centered : numpy.ndarray
        Array of shape ``(T, K)``, already mean-centred.
    window_size : int or None
        Embedding window length. When ``None``, ``T // 2`` is used. Must lie in
        ``[2, T // 2]``.
    n_components : int
        Number of leading SVD components kept.
    return_components : bool, optional
        If ``True``, return the individual reconstructed components and the
        singular values. Default is ``False``.
    device : str or None, optional
        PyTorch device string. When ``None``, ``"cuda"`` is used if available,
        otherwise ``"cpu"``.

    Returns
    -------
    numpy.ndarray
        Reconstructed array of shape ``(K, T)`` when ``return_components`` is
        ``False``.
    tuple of numpy.ndarray
        When ``return_components`` is ``True``, ``(components, singular_values)``
        with ``components`` of shape ``(K, T, R)`` and ``singular_values`` of
        shape ``(R,)``.
    """
    torch = _try_import_torch()
    if torch is None:
        # Torch not installed; fallback to NumPy path.
        return mssa_reconstruct_numpy(
            data_centered, window_size, n_components, return_components
        )

    t, k, ws, r = _validate_inputs(data_centered, window_size, n_components)
    n = t - ws + 1
    dev = _resolve_torch_device(torch, device)

    x = torch.as_tensor(data_centered, dtype=torch.float64, device=dev)

    traj_blocks = []
    for idx in range(k):
        # (N, WS) -> transpose to (WS, N)
        traj_blocks.append(x[:, idx].unfold(0, ws, 1).T)
    trajectory = torch.cat(traj_blocks, dim=0)

    u, s, vt = torch.linalg.svd(trajectory, full_matrices=False)
    u_r = u[:, :r]
    s_r = s[:r]
    vt_r = vt[:r, :]

    if not return_components:
        x_rank = (u_r * s_r) @ vt_r  # (K*WS, N)
        blocks = x_rank.view(k, ws, n)
        reconstructed = _diagonal_averaging_torch_batch(blocks, torch)  # (K, T)
        return reconstructed.cpu().numpy()

    # Elementary reconstructed matrix for each component, batched over comp/channel.
    elem = torch.einsum("kc,c,cn->ckn", u_r, s_r, vt_r)  # (R, K*WS, N)
    blocks = elem.view(r, k, ws, n).reshape(r * k, ws, n)
    averaged = _diagonal_averaging_torch_batch(blocks, torch)  # (R*K, T)
    components = averaged.view(r, k, t).permute(1, 2, 0)  # (K, T, R)
    return components.contiguous().cpu().numpy(), s_r.cpu().numpy()


def mssa_reconstruct_torch_batch(
    data_centered_list: list[np.ndarray],
    window_size: int | None,
    n_components: int,
    return_components: bool = False,
    device: str | None = None,
) -> list[np.ndarray] | list[tuple[np.ndarray, np.ndarray]]:
    """Batch version of :func:`mssa_reconstruct_torch`.

    Process multiple pixels efficiently using batch SVD. Falls back to
    :func:`mssa_reconstruct_numpy`, one pixel at a time, when PyTorch is not
    installed.

    Parameters
    ----------
    data_centered_list : list of numpy.ndarray
        Normalised ``(T, K)`` arrays, one per pixel.
    window_size : int or None
        M-SSA window size; ``T // 2`` when None.
    n_components : int
        Number of components to retain.
    return_components : bool, default False
        If True, return the components and singular values instead of the
        reconstruction.
    device : str or None, optional
        Torch device; selected automatically when None.

    Returns
    -------
    list of numpy.ndarray or list of tuple
        One reconstruction per pixel, or one ``(components, singular_values)``
        tuple per pixel when ``return_components`` is True.
    """
    torch = _try_import_torch()
    if torch is None:
        return [
            mssa_reconstruct_numpy(data, window_size, n_components, return_components)
            for data in data_centered_list
        ]

    if not data_centered_list:
        return []

    # Validate all pixels have same shape (T, K)
    t, k, ws, r = _validate_inputs(data_centered_list[0], window_size, n_components)
    n = t - ws + 1
    dev = _resolve_torch_device(torch, device)

    # Stack all pixels: (N_pixels, T, K)
    batch_tensor = torch.stack(
        [
            torch.as_tensor(data, dtype=torch.float64, device=dev)
            for data in data_centered_list
        ],
        dim=0,
    )

    n_pixels = len(data_centered_list)

    # Unfold each spatial dimension to create trajectory blocks
    # For dim idx, unfold: (N_pixels, T) -> (N_pixels, N, WS)
    # Then transpose: (N_pixels, N, WS) -> (N_pixels, WS, N)
    # Stack all K dimensions: (N_pixels, K*WS, N)
    traj_blocks = []
    for idx in range(k):
        unfolded = batch_tensor[:, :, idx].unfold(1, ws, 1)  # (N_pixels, N, WS)
        unfolded = unfolded.transpose(1, 2)  # (N_pixels, WS, N)
        traj_blocks.append(unfolded)

    trajectory_batch = torch.cat(traj_blocks, dim=1)  # (N_pixels, K*WS, N)

    # Batch SVD
    u, s, vt = torch.linalg.svd(trajectory_batch, full_matrices=False)
    # u: (N_pixels, K*WS, min(K*WS, N))
    # s: (N_pixels, min(K*WS, N))
    # vt: (N_pixels, min(K*WS, N), N)

    r_max = min(r, s.shape[-1])
    u_r = u[:, :, :r_max]  # (N_pixels, K*WS, r_max)
    s_r = s[:, :r_max]  # (N_pixels, r_max)
    vt_r = vt[:, :r_max, :]  # (N_pixels, r_max, N)

    # Vectorized across all pixels at once: no per-pixel Python loop.
    if not return_components:
        x_rank = torch.bmm(u_r * s_r.unsqueeze(1), vt_r)  # (P, K*WS, N)
        blocks = x_rank.view(n_pixels * k, ws, n)
        averaged = _diagonal_averaging_torch_batch(blocks, torch)  # (P*K, T)
        reconstructed = averaged.view(n_pixels, k, t)
        return [reconstructed[pix].cpu().numpy() for pix in range(n_pixels)]

    # Elementary reconstructed matrix per pixel and component, batched over pixel/comp/channel.
    elem = torch.einsum("pkc,pc,pcn->pckn", u_r, s_r, vt_r)  # (P, R, K*WS, N)
    blocks = elem.reshape(n_pixels * r_max * k, ws, n)
    averaged = _diagonal_averaging_torch_batch(blocks, torch)  # (P*R*K, T)
    components = averaged.view(n_pixels, r_max, k, t).permute(
        0, 2, 3, 1
    )  # (P, K, T, R)
    components = components.contiguous()
    return [
        (components[pix].cpu().numpy(), s_r[pix].cpu().numpy())
        for pix in range(n_pixels)
    ]


def _try_import_pymssa():
    try:
        from pymssa import MSSA  # type: ignore

        return MSSA
    except ModuleNotFoundError:
        return None


def mssa_reconstruct_pymssa(
    data_centered: np.ndarray,
    window_size: int | None,
    n_components: int,
    return_components: bool = False,
) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Reconstruct a multichannel time series with M-SSA using the ``pymssa`` package.

    The ``pymssa.MSSA`` model is fitted with an exact SVD, retrying with a
    randomized SVD if the exact one fails.

    Parameters
    ----------
    data_centered : numpy.ndarray
        Array of shape ``(T, K)``, already mean-centred.
    window_size : int or None
        Embedding window length passed to ``pymssa.MSSA``.
    n_components : int
        Number of components passed to ``pymssa.MSSA``.
    return_components : bool, optional
        If ``True``, return the individual reconstructed components and the
        singular values. Default is ``False``.

    Returns
    -------
    numpy.ndarray
        Sum of the reconstructed components, of shape ``(K, T)``, when
        ``return_components`` is ``False``.
    tuple of numpy.ndarray
        When ``return_components`` is ``True``, ``(components, singular_values)``
        as returned by ``pymssa`` (``components_`` and ``singular_values_``).

    Raises
    ------
    ImportError
        If the ``pymssa`` package is not installed.
    """
    MSSA = _try_import_pymssa()
    if MSSA is None:
        raise ImportError("pymssa backend requested but pymssa is not installed")

    try:
        mssa = MSSA(
            window_size=window_size,
            n_components=n_components,  # type: ignore[arg-type]
            verbose=False,
            svd_method="exact",
        )
        mssa.fit(data_centered)
    except ValueError:
        mssa = MSSA(
            window_size=window_size,
            n_components=n_components,  # type: ignore[arg-type]
            verbose=False,
            svd_method="randomized",
        )
        mssa.fit(data_centered)

    if not return_components:
        return mssa.components_.sum(axis=2)
    return mssa.components_, mssa.singular_values_


def select_backend(backend: MSSABackend = "auto") -> MSSABackend:
    """Resolve a requested backend and warn when an optional backend is unavailable."""
    if backend == "torch_cpu":
        if _try_import_torch() is None:
            warnings.warn(
                "backend='torch_cpu' requested but torch is not installed; falling back to 'numpy'.",
                RuntimeWarning,
                stacklevel=2,
            )
            return "numpy"
        return backend
    if backend == "torch_gpu":
        torch = _try_import_torch()
        if torch is None:
            warnings.warn(
                "backend='torch_gpu' requested but torch is not installed; falling back to 'numpy'.",
                RuntimeWarning,
                stacklevel=2,
            )
            return "numpy"
        if not torch.cuda.is_available():
            warnings.warn(
                "backend='torch_gpu' requested but no GPU accelerator is available; falling back to 'numpy'.",
                RuntimeWarning,
                stacklevel=2,
            )
            return "numpy"
        return backend
    if backend == "pymssa":
        if _try_import_pymssa() is None:
            warnings.warn(
                "backend='pymssa' requested but pymssa is not installed; falling back to 'numpy'.",
                RuntimeWarning,
                stacklevel=2,
            )
            return "numpy"
        return backend
    if backend != "auto":
        return backend
    torch = _try_import_torch()
    if torch is not None and torch.cuda.is_available():
        return "torch_gpu"
    return "numpy"


def resolve_mssa_backend(backend: MSSABackend) -> tuple[str, str | None]:
    """Resolve a single MSSABackend value into an (engine, device) pair.

    'auto' is resolved first via select_backend. Raises if 'torch_gpu' is
    requested but torch/an accelerator is not available.
    """
    backend = select_backend(backend)

    if backend == "torch_cpu":
        return "torch", "cpu"

    if backend == "torch_gpu":
        torch = _try_import_torch()
        if torch is None:
            raise ImportError(
                "backend='torch_gpu' requested but torch is not installed"
            )
        if not torch.cuda.is_available():
            raise RuntimeError(
                "backend='torch_gpu' requested but no GPU accelerator is available"
            )
        return "torch", "cuda"

    return backend, None
