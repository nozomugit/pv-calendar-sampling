set -eu
export LC_TIME=C
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
mkdir -p outputs
python prepare.py
python planning.py
python verify.py
python season.py
python revision.py
python tree.py
python listing.py
python figure.py
python municipal.py
python refit.py
python bill_models.py
python programme_figures.py
