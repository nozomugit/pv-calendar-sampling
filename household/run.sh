#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python prepare.py
python bench.py
python profiles.py
python scenarios.py
python influence.py
python sampling.py
python resolution.py
python verify.py
python figure.py
