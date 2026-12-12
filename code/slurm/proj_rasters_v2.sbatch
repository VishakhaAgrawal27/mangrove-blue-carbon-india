#!/bin/bash
# Full-grid rasters for the reported projection configuration (ensemble + per-site R_s),
# for the three sites shown in the habitat-squeeze figure.
#   sbatch code/slurm/proj_rasters_v2.sbatch
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/proj_rasters_v2_%j.out
#SBATCH --job-name=mng_prast
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GDAL_NUM_THREADS=4
cd "$PROJ"
for s in muthupet krishna sundarbans; do
  echo "[prast] === $s ==="
  python -u code/scripts/sdm_projection_v2.py --site "$s" --write-rasters
done
echo "[prast] COMPLETE"
