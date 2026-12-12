#!/bin/bash
# P39 A2: salinity timing test. Parity with mvi_multiwindow.json first; writes salinity_leakage_compare.json.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --time=0-08:00:00
#SBATCH --output=logs/salinity_leakage_%j.out
#SBATCH --job-name=mng_salchk
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src"; export OMP_NUM_THREADS=4
cd "$PROJ"
python -u code/scripts/salinity_leakage_compare.py
echo "[salchk] COMPLETE"
