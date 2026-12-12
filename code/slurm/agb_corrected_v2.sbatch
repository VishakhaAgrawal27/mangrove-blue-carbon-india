#!/bin/bash
# Field-corrected carbon at risk on BOTH bases:
#   1) parity  -> legacy single-basin bounds; must reproduce the published agb_corrected.json
#   2) v2      -> per-site relative-SLR corrected bounds; the basis reported in the manuscript
# Runs on the login node OOM at Sundarbans scale, so it is a job.
#   sbatch code/slurm/agb_corrected_v2.sbatch
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=0-06:00:00
#SBATCH --output=logs/agb_corr_v2_%j.out
#SBATCH --job-name=mng_agbcorr
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"
source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GDAL_NUM_THREADS=4
cd "$PROJ"

echo "[agbcorr] === 1/2 PARITY: legacy bounds ==="
python -u code/scripts/agb_correct.py \
    --bounds outputs/sdm/o4o5_bounds.json \
    --out    outputs/sdm/agb_corrected_parity.json

echo "[agbcorr] === 2/2 CORRECTED: per-site relative-SLR bounds ==="
python -u code/scripts/agb_correct.py \
    --bounds outputs/sdm/o4o5_bounds_v2_corrected.json \
    --out    outputs/sdm/agb_corrected_v2.json

echo "[agbcorr] COMPLETE"
