"""Hardware-aware float64 compute routing for CPU (MKL/OpenBLAS/Numba) and CUDA.

All routines preserve float64 numerical semantics across CPU and GPU backends.
Optional packages (PyTorch, Numba) degrade cleanly to NumPy/SciPy when absent so
collaborators without Docker or NVIDIA GPUs can run identical mathematical code.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

try:
    import torch
except ImportError:  # pragma: no cover - optional in CPU-only uv environments
    torch = None  # type: ignore[assignment]

try:
    import numba
except ImportError:  # pragma: no cover - optional in CPU-only uv environments
    numba = None  # type: ignore[assignment]

BackendChoice = Literal["auto", "cpu", "cuda"]

DEFAULT_ROUTING_CONFIG: dict[str, int] = {
    "batched_slogdet_min_batch": 256,
    "batched_slogdet_min_total_work": 65_536,
    "batched_eigvalsh_min_batch": 128,
    "batched_eigvalsh_max_dim": 32,
    "single_cholesky_min_dim": 700,
}


@dataclass(frozen=True)
class RuntimeInfo:
    """Snapshot of the active compute runtime for reproducible experiment logs."""

    python_version: str
    cpu_count: int
    compute_mode: str
    blas_threads: dict[str, str | None]
    torch_version: str | None
    cuda_available: bool
    cuda_device_name: str | None
    cuda_capability: tuple[int, int] | None
    numba_version: str | None


def load_compute_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load workstation compute configuration YAML."""
    if path is None:
        path = Path(__file__).resolve().parents[2] / "configs" / "compute_workstation.yaml"
    else:
        path = Path(path)
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def cuda_is_available() -> bool:
    """Return True when PyTorch is installed and a CUDA device is usable."""
    return bool(torch is not None and torch.cuda.is_available())


def detect_runtime() -> RuntimeInfo:
    """Inspect active Python, thread pinning, CUDA, and Numba availability."""
    has_cuda = cuda_is_available()
    device_name = torch.cuda.get_device_name(0) if has_cuda else None
    capability = tuple(torch.cuda.get_device_capability(0)) if has_cuda else None
    return RuntimeInfo(
        python_version=platform.python_version(),
        cpu_count=os.cpu_count() or 1,
        compute_mode=os.environ.get("FSAE_COMPUTE_MODE", "unspecified"),
        blas_threads={
            key: os.environ.get(key)
            for key in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        torch_version=getattr(torch, "__version__", None),
        cuda_available=has_cuda,
        cuda_device_name=device_name,
        cuda_capability=capability,
        numba_version=getattr(numba, "__version__", None),
    )


def single_thread_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Build environment variables pinning BLAS/OpenMP to 1 thread per worker."""
    env = dict(os.environ if base is None else base)
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "1"
    return env


def _resolve_routing(routing: dict[str, int] | None) -> dict[str, int]:
    merged = dict(DEFAULT_ROUTING_CONFIG)
    if routing:
        for key in merged:
            if key in routing:
                merged[key] = int(routing[key])
    return merged


def select_batched_logdet_backend(
    batch_size: int,
    dim: int,
    backend: BackendChoice = "auto",
    routing: dict[str, int] | None = None,
) -> Literal["cpu", "cuda"]:
    """Choose CPU or CUDA float64 backend for batched SPD logdet evaluation."""
    if backend == "cpu":
        return "cpu"
    if backend == "cuda":
        if not cuda_is_available():
            raise RuntimeError("CUDA backend requested but PyTorch CUDA is unavailable.")
        return "cuda"
    if not cuda_is_available():
        return "cpu"
    cfg = _resolve_routing(routing)
    total_work = batch_size * dim * dim
    if (
        batch_size >= cfg["batched_slogdet_min_batch"]
        and total_work >= cfg["batched_slogdet_min_total_work"]
    ):
        return "cuda"
    return "cpu"


def select_batched_min_eigval_backend(
    batch_size: int,
    dim: int,
    backend: BackendChoice = "auto",
    routing: dict[str, int] | None = None,
) -> Literal["cpu", "cuda"]:
    """Choose CPU or CUDA float64 backend for batched symmetric min-eigenvalue.

    Benchmarks on RTX 5090 + cuSOLVER show batched eigvalsh degrades sharply
    once matrix dimension exceeds 32; auto mode enforces a max-dim guard.
    """
    if backend == "cpu":
        return "cpu"
    if backend == "cuda":
        if not cuda_is_available():
            raise RuntimeError("CUDA backend requested but PyTorch CUDA is unavailable.")
        return "cuda"
    if not cuda_is_available():
        return "cpu"
    cfg = _resolve_routing(routing)
    if batch_size >= cfg["batched_eigvalsh_min_batch"] and dim <= cfg["batched_eigvalsh_max_dim"]:
        return "cuda"
    return "cpu"


def batched_logdet_spd(
    matrices: np.ndarray,
    backend: BackendChoice = "auto",
    routing: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute float64 log-determinant and SPD validity mask for batched matrices.

    Parameters
    ----------
    matrices:
        Array of shape ``(B, n, n)`` representing symmetric matrices.

    Returns
    -------
    logdets:
        Float64 array of shape ``(B,)``; non-SPD entries receive ``-np.inf``.
    is_spd:
        Boolean array of shape ``(B,)`` indicating Cholesky success.
    """
    arr = np.asarray(matrices, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2]:
        raise ValueError(f"Expected shape (B, n, n), got {arr.shape}.")
    batch_size, dim, _ = arr.shape
    if batch_size == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=bool)

    chosen = select_batched_logdet_backend(batch_size, dim, backend=backend, routing=routing)
    if chosen == "cuda":
        assert torch is not None
        tensor = torch.as_tensor(arr, dtype=torch.float64, device="cuda")
        chol, info = torch.linalg.cholesky_ex(tensor)
        valid = info == 0
        diag = torch.diagonal(chol, dim1=-2, dim2=-1)
        safe_diag = torch.where(valid.unsqueeze(-1), diag, torch.ones_like(diag))
        logdets = 2.0 * torch.sum(torch.log(safe_diag), dim=-1)
        logdets = torch.where(valid, logdets, torch.full_like(logdets, float("-inf")))
        return logdets.cpu().numpy(), valid.cpu().numpy()

    logdets_cpu = np.full(batch_size, -np.inf, dtype=np.float64)
    valid_cpu = np.zeros(batch_size, dtype=bool)
    for idx in range(batch_size):
        try:
            chol_i = np.linalg.cholesky(arr[idx])
        except np.linalg.LinAlgError:
            continue
        diag_i = np.diag(chol_i)
        if np.all(np.isfinite(diag_i)) and np.all(diag_i > 0.0):
            logdets_cpu[idx] = 2.0 * float(np.sum(np.log(diag_i)))
            valid_cpu[idx] = True
    return logdets_cpu, valid_cpu


def batched_min_eigval_spd(
    matrices: np.ndarray,
    backend: BackendChoice = "auto",
    routing: dict[str, int] | None = None,
) -> np.ndarray:
    """Compute float64 minimum eigenvalue for a batch of symmetric matrices."""
    arr = np.asarray(matrices, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1] != arr.shape[2]:
        raise ValueError(f"Expected shape (B, n, n), got {arr.shape}.")
    batch_size, dim, _ = arr.shape
    if batch_size == 0:
        return np.empty((0,), dtype=np.float64)

    chosen = select_batched_min_eigval_backend(batch_size, dim, backend=backend, routing=routing)
    if chosen == "cuda":
        assert torch is not None
        tensor = torch.as_tensor(arr, dtype=torch.float64, device="cuda")
        eigvals = torch.linalg.eigvalsh(tensor)
        return eigvals[:, 0].cpu().numpy()

    return np.linalg.eigvalsh(arr)[:, 0].astype(np.float64, copy=False)
