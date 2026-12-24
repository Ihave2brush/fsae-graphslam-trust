from __future__ import annotations

import numpy as np
import pytest

from fsae_graphslam.compute import (
    batched_logdet_spd,
    batched_min_eigval_spd,
    cuda_is_available,
    detect_runtime,
    load_compute_config,
    select_batched_logdet_backend,
    select_batched_min_eigval_backend,
    single_thread_env,
)


def _make_spd_batch(batch: int, dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((batch, dim, dim))
    eye = np.eye(dim, dtype=np.float64)[None, :, :]
    return np.einsum("bij,bkj->bik", a, a) + dim * eye


def test_workstation_config_and_runtime_info():
    cfg = load_compute_config()
    assert cfg["cpu"]["physical_cores"] == 16
    assert cfg["gpu"]["default_dtype"] == "float64"
    assert cfg["gpu"]["batched_eigvalsh_max_dim"] == 32
    assert cfg["ros2"]["in_optimization_loop"] is False

    info = detect_runtime()
    assert info.cpu_count >= 1
    env = single_thread_env({})
    assert env["OPENBLAS_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "1"
    assert env["OMP_NUM_THREADS"] == "1"


def test_batched_logdet_and_min_eigval_cpu_with_singular_case():
    mats = _make_spd_batch(6, 7, seed=42)
    mats[2] = np.zeros((7, 7), dtype=np.float64)
    mats[4, :, :] = np.eye(7, dtype=np.float64)
    mats[4, 0, 0] = -0.5

    logdets, valid = batched_logdet_spd(mats, backend="cpu")
    assert valid.tolist() == [True, True, False, True, False, True]
    assert np.isneginf(logdets[2]) and np.isneginf(logdets[4])

    for i in (0, 1, 3, 5):
        sign, ref = np.linalg.slogdet(mats[i])
        assert sign > 0
        np.testing.assert_allclose(logdets[i], ref, rtol=1e-12, atol=1e-12)

    min_eigs = batched_min_eigval_spd(mats, backend="cpu")
    ref_eigs = np.linalg.eigvalsh(mats)[:, 0]
    np.testing.assert_allclose(min_eigs, ref_eigs, rtol=1e-12, atol=1e-12)


def test_auto_routing_guards():
    assert select_batched_logdet_backend(16, 10, backend="auto") == "cpu"
    assert select_batched_min_eigval_backend(500, 64, backend="auto") == "cpu"
    if cuda_is_available():
        assert select_batched_logdet_backend(1024, 30, backend="auto") == "cuda"
        assert select_batched_min_eigval_backend(256, 30, backend="auto") == "cuda"


@pytest.mark.skipif(not cuda_is_available(), reason="CUDA unavailable in this environment")
def test_cuda_matches_cpu_float64_exactness():
    mats = _make_spd_batch(32, 12, seed=7)
    mats[5] = np.zeros((12, 12), dtype=np.float64)

    ld_cpu, ok_cpu = batched_logdet_spd(mats, backend="cpu")
    ld_gpu, ok_gpu = batched_logdet_spd(mats, backend="cuda")
    assert np.array_equal(ok_cpu, ok_gpu)
    np.testing.assert_allclose(ld_gpu[ok_gpu], ld_cpu[ok_cpu], rtol=1e-11, atol=1e-11)
    assert np.isneginf(ld_gpu[5])

    eig_cpu = batched_min_eigval_spd(mats, backend="cpu")
    eig_gpu = batched_min_eigval_spd(mats, backend="cuda")
    np.testing.assert_allclose(eig_gpu, eig_cpu, rtol=1e-11, atol=1e-11)
