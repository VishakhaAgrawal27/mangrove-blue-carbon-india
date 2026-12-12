#!/bin/bash
# P41 review: why the single best member at the Gulf of Kachchh loses less habitat with the larger uniform rise
# (Table B2). Refits the run's GBM exactly (parity with the published loss fractions first). Read only.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=16000M
#SBATCH --time=01:00:00
#SBATCH --output=logs/diag_kachchh_b2_%j.out
#SBATCH --job-name=mng_diagk
set -euo pipefail
PROJ="${MANGROVE_ROOT:-/scratch/your_username/mangrove}"
export MANGROVE_ROOT="$PROJ" MANGROVE_PATHS__SCRATCH_ROOT="$PROJ"
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src" OMP_NUM_THREADS=4 GDAL_NUM_THREADS=4
export TMPDIR=/ssd_scratch/your_username/mangrove_tmp/tmp; mkdir -p "$TMPDIR"
cd "$PROJ"
/usr/bin/time -f "[peak] diag_kachchh_b2: %M kB, %e s" python -u code/scripts/diag_kachchh_b2.py
