#!/bin/bash
# Quantify the temporal-overlap optimism: re-run the vulnerability validation with the pre-2020
# sensitivity layer substituted in, identical folds/sampling/seed, parity-checked first.
# Chained to run after sensitivity_leakage.sbatch has built all six restricted layers.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 8
#SBATCH --mem=36G
#SBATCH --time=0-06:00:00
#SBATCH --output=logs/sens_compare_%j.out
#SBATCH --job-name=mng_scmp
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$PROJ"
python -u code/scripts/sensitivity_leakage_compare.py
echo "[scmp] COMPLETE"
