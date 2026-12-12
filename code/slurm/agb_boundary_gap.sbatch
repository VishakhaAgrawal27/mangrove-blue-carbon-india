#!/bin/bash
# F-068 boundary number: both biomass models on the same pixels (scoped to that one number). New output only.
# Memory: two single-model predicts (1.43 GB of full-grid arrays each at Sundarbans) + the map + one 1.5 GB block;
# far below the full remap's 22-25 GB, which also trained three ensembles and built carbon. 24000M -> 8 cores.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 8
#SBATCH --mem=24000M
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/agb_boundary_gap_%j.out
#SBATCH --job-name=mng_bgap
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src"; export OMP_NUM_THREADS=8 GDAL_NUM_THREADS=8
cd "$PROJ"
/usr/bin/time -v python -u code/scripts/agb_boundary_gap.py
echo "[bgap] COMPLETE"
