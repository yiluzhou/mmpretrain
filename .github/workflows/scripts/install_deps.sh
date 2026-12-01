#!/usr/bin/env bash
# Install MMEngine and MMCV for MMPretrain from the forks' branches.
#
# Upstream MMEngine and MMCV have no releases for Python 3.13+, NumPy 2 and
# PyTorch 2.10+, so they are built from source. PyTorch and torchvision must
# already be installed. MMCV compiles its CUDA operators when CUDA is visible
# or FORCE_CUDA=1 is set, and only CPU operators otherwise. Mirrors the
# commands in docs/en/get_started.md.
#
#   FORK=https://github.com/<user> BRANCH=modernize-2026 bash install_deps.sh
set -euxo pipefail
FORK=${FORK:-https://github.com/yiluzhou}
BRANCH=${BRANCH:-modernize-2026}

python -m pip install -U pip setuptools wheel ninja numpy \
    opencv-python-headless
python -m pip install "mmengine @ git+${FORK}/mmengine.git@${BRANCH}"
python -m pip install --no-build-isolation -v \
    "mmcv @ git+${FORK}/mmcv.git@${BRANCH}"
