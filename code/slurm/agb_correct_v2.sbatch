#!/bin/bash
# Field-corrected biomass scaling re-run. Two passes: a parity pass against the legacy bounds (must
# reproduce outputs/sdm/agb_corrected.json exactly) and the corrected pass against the per-site-RSLR,
# full-ensemble bounds. Memory sized for the Sundarbans rasters (28.7M mangrove pixels).
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH --time=0-03:00:00
#SBATCH --output=logs/agb_correct_v2_%j.out
#SBATCH --job-name=mng_agbcorr
set -euo pipefail
cd /scratch/your_username/mangrove
source code/.venv/bin/activate
echo "START $(date) node=$(hostname)"
echo "===== PASS 1: parity (legacy bounds) ====="
python code/scripts/agb_correct.py \
    --bounds outputs/sdm/o4o5_bounds.json \
    --out    outputs/sdm/agb_corrected_parity.json
echo "===== PASS 2: corrected (per-site RSLR, full ensemble) ====="
python code/scripts/agb_correct.py \
    --bounds outputs/sdm/o4o5_bounds_v2_corrected.json \
    --out    outputs/sdm/agb_corrected_v2.json
echo "END $(date) exit=$?"
