FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Preserve the pre-installed PyTorch 2.7.1+cu128 (RTX 5090 sm_120) and MKL-backed NumPy 2.2.6.
RUN python -c "import torch, numpy; print(f'torch=={torch.__version__}\nnumpy=={numpy.__version__}')" \
        > /tmp/base-constraints.txt \
    && pip install --no-cache-dir -c /tmp/base-constraints.txt \
        scipy \
        pandas \
        matplotlib \
        pyyaml \
        numba \
        cvxpy \
        clarabel \
        pytest \
        ruff \
    && rm -f /tmp/base-constraints.txt

WORKDIR /workspace
