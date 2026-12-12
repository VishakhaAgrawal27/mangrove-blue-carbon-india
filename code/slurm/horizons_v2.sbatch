#!/bin/bash
# Carbon-at-risk trajectories on the SAME basis as Tables 5 and 6:
#   - six AUC-weighted ensemble members (--ensemble), matching o4o5_bounds_v2 --mode corrected
#   - per-site relative sea level (rslr_grid_persite.json)
# The earlier run used the original three-model unweighted mean, which cannot reconcile with the
# tables (Sundarbans 2100: 9.544 against the tables' 10.438), so it was cancelled.
#   sbatch code/slurm/horizons_v2.sbatch
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/horizons_v2_%j.out
#SBATCH --job-name=mng_horiz
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GDAL_NUM_THREADS=4
cd "$PROJ"
python -u code/scripts/o4o5_horizons.py --ensemble \
   --rslr outputs/sdm/rslr_grid_persite.json --factors outputs/sdm/agb_corrected_v2.json \
   --out  outputs/sdm/o4o5_horizons_v2.json
echo "[horiz] COMPLETE"
