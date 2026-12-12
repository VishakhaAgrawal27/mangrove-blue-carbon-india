#!/bin/bash
# P39 A1: Landsat salinity-index composites (early 2000-2003, late 2020-2024), read directly from
# Microsoft Planetary Computer; no Earth Engine. Writes new files only; resumable per site/period.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/landsat_si_%j.out
#SBATCH --job-name=mng_lsat_si
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src"; export OMP_NUM_THREADS=4 GDAL_NUM_THREADS=4
cd "$PROJ"
python -u code/scripts/landsat_si_composite.py --sites "${SITES:-sundarbans,kachchh,coringa,bhitarkanika,krishna}" --periods early,late
echo "[lsat_si] COMPLETE"
