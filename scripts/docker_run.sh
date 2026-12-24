#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="${FSAE_DOCKER_IMAGE:-fsae-graphslam:cuda128}"
COMPUTE_MODE="${FSAE_COMPUTE_MODE:-bench}"
USE_GPU="${FSAE_USE_GPU:-1}"

if [[ $# -eq 0 ]]; then
  echo "Usage: scripts/docker_run.sh <command> [args...]" >&2
  echo "  Env: FSAE_COMPUTE_MODE=bench|sweep|multithread (default: bench)" >&2
  echo "       FSAE_USE_GPU=1|0 (default: 1)" >&2
  exit 2
fi

case "${COMPUTE_MODE}" in
  bench)
    BLAS_THREADS=1
    WORKERS=1
    ;;
  sweep)
    BLAS_THREADS=1
    WORKERS="${FSAE_WORKERS:-16}"
    ;;
  multithread)
    BLAS_THREADS="${FSAE_BLAS_THREADS:-16}"
    WORKERS=1
    ;;
  *)
    echo "Unknown FSAE_COMPUTE_MODE='${COMPUTE_MODE}' (expected bench, sweep, or multithread)" >&2
    exit 2
    ;;
esac

DOCKER_ARGS=(
  run --rm
  --ipc=host
  --user "$(id -u):$(id -g)"
  -v "${REPO_ROOT}:/workspace"
  -w /workspace
  -e HOME=/tmp
  -e XDG_CACHE_HOME=/tmp/.cache
  -e MPLCONFIGDIR=/tmp/.mpl
  -e NUMBA_CACHE_DIR=/tmp/.numba_cache
  -e PYTHONPATH=/workspace/src
  -e OPENBLAS_NUM_THREADS="${BLAS_THREADS}"
  -e OMP_NUM_THREADS="${BLAS_THREADS}"
  -e MKL_NUM_THREADS="${BLAS_THREADS}"
  -e NUMEXPR_NUM_THREADS="${BLAS_THREADS}"
  -e FSAE_COMPUTE_MODE="${COMPUTE_MODE}"
  -e FSAE_WORKERS="${WORKERS}"
)

if revision="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null)"; then
  DOCKER_ARGS+=(-e FSAE_REVISION="${revision}")
fi

if [[ -t 0 ]]; then
  DOCKER_ARGS+=(-i)
fi

if [[ "${USE_GPU}" == "1" ]]; then
  DOCKER_ARGS+=(--gpus all)
fi

exec docker "${DOCKER_ARGS[@]}" "${IMAGE_TAG}" "$@"
