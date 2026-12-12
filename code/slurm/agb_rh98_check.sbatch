#!/bin/bash
# Biomass-model check (F-064): parity with Table 3 first, then the canopy-height variants.
# Reads existing tables/rasters; writes outputs/sdm/agb_rh98_check.json only.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/agb_rh98_check_%j.out
#SBATCH --job-name=mng_agbchk
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src"; export OMP_NUM_THREADS=4 GDAL_NUM_THREADS=4
cd "$PROJ"
python -u code/scripts/agb_rh98_check.py
echo "[agbchk] COMPLETE"
