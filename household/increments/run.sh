#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/.."
python ../prepare.py
python analysis.py
python selective.py
g++ -O3 -march=native -fopenmp -fPIC -shared replay.cpp -o replay.so
python replay.py
python full.py
python combine.py
python penalties.py
python verify.py
