"""Distance-aware GraphSLAM and numerical tools for autonomous racing."""

from fsae_graphslam.compute import (
    RuntimeInfo,
    batched_logdet_spd,
    batched_min_eigval_spd,
    cuda_is_available,
    detect_runtime,
    load_compute_config,
    single_thread_env,
)

__all__ = [
    "RuntimeInfo",
    "batched_logdet_spd",
    "batched_min_eigval_spd",
    "cuda_is_available",
    "detect_runtime",
    "load_compute_config",
    "single_thread_env",
]
