#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="${FSAE_DOCKER_IMAGE:-fsae-graphslam:cuda128}"

docker build \
  -f "${REPO_ROOT}/docker/Dockerfile" \
  -t "${IMAGE_TAG}" \
  "${REPO_ROOT}"
