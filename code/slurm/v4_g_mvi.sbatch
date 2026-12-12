#!/bin/bash
# P41 job G: vulnerability-index products the rescore (job D) does not cover -- five- and six-component supervised
# coefficients, six-component site means (Table B3) and equal-weight maps (Figure 4) -- re-derived with the v4 SLR
# component. Parity with the published files first (exact, or nothing is written). Resources: job 48070 peaked at 24 GB in 156 s.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 8
#SBATCH --mem=32000M
#SBATCH --time=06:00:00
#SBATCH --output=logs/v4_g_mvi_%j.out
#SBATCH --job-name=mng_v4g
set -euo pipefail
PROJ="${MANGROVE_ROOT:-/scratch/your_username/mangrove}"
export MANGROVE_ROOT="$PROJ" MANGROVE_PATHS__SCRATCH_ROOT="$PROJ"
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src" OMP_NUM_THREADS=8 GDAL_NUM_THREADS=8
export TMPDIR=/ssd_scratch/your_username/mangrove_tmp/tmp; mkdir -p "$TMPDIR"
cd "$PROJ"
f=$(df --output=avail -BG "$PROJ" | tail -1 | tr -dc 0-9); [ "$f" -ge 5 ] || { echo "[G] STOP: ${f} GB free"; exit 3; }
echo "[G] === mvi_rebuild_v4 --tag v4 ==="
/usr/bin/time -f "[peak] mvi_rebuild_v4: %M kB, %e s" python -u code/scripts/mvi_rebuild_v4.py --tag v4
python -c "import json,sys; json.load(open(sys.argv[1]))" outputs/sdm/mvi_rebuild6_v4.json
echo "[G] COMPLETE"
