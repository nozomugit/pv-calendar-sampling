#!/usr/bin/env bash
set -euo pipefail
base=$(cd "${1:?Pass the reference repository directory}" && pwd -P)
cd "$(dirname "$0")"
export LC_TIME=C OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
test -f "$base/outputs/refit.csv" && test -f "$base/outputs/municipal.csv" || { echo 'Check the reference checkout and its outputs/ directory.' >&2; exit 1; }
(cd "$base" && python prepare.py)
python cams/process.py
python evdata/prepare_ev.py
(cd grid && python tokyo.py)
for step in australia refit_carbon refine fixed_budget japan_transfer conditional local_benchmark; do
    echo "Running $step"
    python "$step.py" "$base"
done
python verify.py
