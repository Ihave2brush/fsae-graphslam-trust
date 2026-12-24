"""Reproducible CPU vs CUDA float64 benchmark for workstation compute routing."""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from fsae_graphslam.compute import (
    batched_logdet_spd,
    batched_min_eigval_spd,
    cuda_is_available,
    detect_runtime,
    single_thread_env,
)


def _make_spd_batch(batch: int, dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((batch, dim, dim))
    eye = np.eye(dim, dtype=np.float64)[None, :, :]
    return np.einsum("bij,bkj->bik", a, a) + dim * eye


def _bench_ms(fn, *, warmup: int = 1, reps: int = 3, sync_cuda: bool = False) -> float:
    if sync_cuda:
        import torch
    for _ in range(warmup):
        fn()
    if sync_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    if sync_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1000.0


def _worker_cholesky_task(args: tuple[int, int, int]) -> float:
    seed, dim, steps = args
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((dim, dim))
    h = a @ a.T + dim * np.eye(dim)
    total = 0.0
    for _ in range(steps):
        chol = np.linalg.cholesky(h)
        total += float(np.sum(np.log(np.diag(chol))))
    return total


def main() -> None:
    info = detect_runtime()
    print("=== Runtime Info ===")
    print(info)
    has_cuda = cuda_is_available()

    print("\n=== Batched Float64 logdet (ms) ===")
    for batch, dim in [(1000, 30), (10000, 30), (50000, 30), (2000, 80)]:
        mats = _make_spd_batch(batch, dim, seed=100 + dim)
        t_cpu = _bench_ms(lambda m=mats: batched_logdet_spd(m, backend="cpu"))
        if has_cuda:
            t_gpu = _bench_ms(
                lambda m=mats: batched_logdet_spd(m, backend="cuda"),
                sync_cuda=True,
            )
            ld_c, ok_c = batched_logdet_spd(mats[:32], backend="cpu")
            ld_g, ok_g = batched_logdet_spd(mats[:32], backend="cuda")
            max_err = float(np.max(np.abs(ld_c[ok_c] - ld_g[ok_g])))
            print(
                f"B={batch:5d}, n={dim:2d} | CPU={t_cpu:8.2f} ms | "
                f"CUDA-FP64={t_gpu:7.2f} ms | speedup={t_cpu / t_gpu:5.2f}x | "
                f"max_err={max_err:.2e}"
            )
        else:
            print(f"B={batch:5d}, n={dim:2d} | CPU={t_cpu:8.2f} ms | CUDA=N/A")

    print("\n=== Batched Float64 min_eigval (E-optimality, ms) ===")
    for batch, dim in [(500, 30), (1000, 50)]:
        mats = _make_spd_batch(batch, dim, seed=200 + dim)
        t_cpu = _bench_ms(lambda m=mats: batched_min_eigval_spd(m, backend="cpu"))
        if has_cuda:
            t_gpu = _bench_ms(
                lambda m=mats: batched_min_eigval_spd(m, backend="cuda"),
                sync_cuda=True,
            )
            t_auto = _bench_ms(
                lambda m=mats: batched_min_eigval_spd(m, backend="auto"),
                sync_cuda=True,
            )
            print(
                f"B={batch:5d}, n={dim:2d} | CPU={t_cpu:8.2f} ms | "
                f"CUDA-FP64={t_gpu:8.2f} ms | AUTO={t_auto:8.2f} ms"
            )
        else:
            print(f"B={batch:5d}, n={dim:2d} | CPU={t_cpu:8.2f} ms | CUDA=N/A")

    print("\n=== Multi-process CPU Sweep Scaling (n=200 Cholesky x 160 tasks x 80 steps) ===")
    tasks = [(i, 200, 80) for i in range(160)]
    t0 = time.perf_counter()
    for task in tasks:
        _worker_cholesky_task(task)
    t_serial = (time.perf_counter() - t0) * 1000.0

    _ = single_thread_env()
    workers = min(16, info.cpu_count)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_worker_cholesky_task, tasks))
    t_par = (time.perf_counter() - t0) * 1000.0
    print(
        f"serial={t_serial:7.2f} ms | {workers}-workers={t_par:7.2f} ms | "
        f"speedup={t_serial / t_par:5.2f}x"
    )

    if info.numba_version is not None:
        from numba import njit

        @njit(cache=True)
        def _rank2_gain_batch_numba(p_blocks: np.ndarray, u_blocks: np.ndarray) -> np.ndarray:
            n_cand = p_blocks.shape[0]
            out = np.empty(n_cand, dtype=np.float64)
            for k in range(n_cand):
                # 2x2 matrix M = I_2 + U^T P U where P is 5x5 and U is 5x2
                m00 = 1.0
                m01 = 0.0
                m11 = 1.0
                for a in range(5):
                    pa_u0 = 0.0
                    pa_u1 = 0.0
                    for b in range(5):
                        pa_u0 += p_blocks[k, a, b] * u_blocks[k, b, 0]
                        pa_u1 += p_blocks[k, a, b] * u_blocks[k, b, 1]
                    m00 += u_blocks[k, a, 0] * pa_u0
                    m01 += u_blocks[k, a, 0] * pa_u1
                    m11 += u_blocks[k, a, 1] * pa_u1
                out[k] = np.log(m00 * m11 - m01 * m01)
            return out

        rng = np.random.default_rng(77)
        a_blk = rng.standard_normal((20_000, 5, 5))
        p_blk = np.einsum("bij,bkj->bik", a_blk, a_blk) + 2.0 * np.eye(5)[None, :, :]
        u_blk = rng.standard_normal((20_000, 5, 2))

        # NumPy einsum baseline vs Numba JIT for rank-2 greedy candidate scoring
        def _numpy_rank2():
            pu = np.einsum("bij,bjk->bik", p_blk, u_blk)
            m = np.eye(2)[None, :, :] + np.einsum("bji,bjk->bik", u_blk, pu)
            return np.log(m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0])

        _ = _rank2_gain_batch_numba(p_blk[:8], u_blk[:8])  # JIT compile warmup
        t_np = _bench_ms(_numpy_rank2, warmup=1, reps=5)
        t_nb = _bench_ms(lambda: _rank2_gain_batch_numba(p_blk, u_blk), warmup=1, reps=5)
        err_nb = float(np.max(np.abs(_numpy_rank2() - _rank2_gain_batch_numba(p_blk, u_blk))))
        print("\n=== Rank-2 D-opt Candidate Scoring (20,000 candidates, 5x5 subblocks) ===")
        print(
            f"NumPy-einsum={t_np:6.2f} ms | Numba-JIT={t_nb:6.2f} ms | "
            f"speedup={t_np / t_nb:5.2f}x | max_err={err_nb:.2e}"
        )


if __name__ == "__main__":
    main()
