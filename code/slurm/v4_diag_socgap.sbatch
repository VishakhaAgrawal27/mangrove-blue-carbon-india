#!/bin/bash
# FINDINGS F-087: pre-registered consistency check for the soil gap fill (read-only except one JSON).
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=12000M
#SBATCH --time=0-01:00:00
#SBATCH --output=logs/v4_diag_socgap_%j.out
#SBATCH --job-name=mng_v4sg
set -euo pipefail
PROJ="${MANGROVE_ROOT:-/scratch/your_username/mangrove}"
export MANGROVE_ROOT="$PROJ" MANGROVE_PATHS__SCRATCH_ROOT="$PROJ"
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src" OMP_NUM_THREADS=4 GDAL_NUM_THREADS=4 TMPDIR=/ssd_scratch/your_username/mangrove_tmp/tmp
cd "$PROJ"
/usr/bin/time -f "[peak] %M kB, %e s" python -u code/scripts/diag_soc_gap.py
