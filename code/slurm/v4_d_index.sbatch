#!/bin/bash
# P41 job D: vulnerability-index SLR component with the AR6-based threshold (gate G3: v3 thresholds must rebuild
# mvi_slr_v3 first), then every index number rescored with it (slr_rescore_v3.py --tag v4; its own parity block
# re-checks the published numbers before the swap). Resources as slr_rescore_v3 (64G).
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/v4_d_index_%j.out
#SBATCH --job-name=mng_v4d
set -euo pipefail
PROJ="${MANGROVE_ROOT:-/scratch/your_username/mangrove}"
export MANGROVE_ROOT="$PROJ" MANGROVE_PATHS__SCRATCH_ROOT="$PROJ"
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src" OMP_NUM_THREADS=4 GDAL_NUM_THREADS=4
export TMPDIR=/ssd_scratch/your_username/mangrove_tmp/tmp; mkdir -p "$TMPDIR"
cd "$PROJ"
T(){ /usr/bin/time -f "[peak] $1: %M kB, %e s" "${@:2}"; }
f=$(df --output=avail -BG "$PROJ" | tail -1 | tr -dc 0-9); [ "$f" -ge 1 ] || { echo "[D] STOP: ${f} GB free"; exit 3; }
echo "[D] === 1 SLR component v4 (G3) ==="
[ -f outputs/sdm/slr_component_v4.json ] && grep -q '"parity": "PASS"' outputs/sdm/slr_component_v4.json \
  || T slr_component python -u code/scripts/slr_component_v4.py --grid outputs/sdm/rslr_grid_owncell_v4.json --tag v4
echo "[D] === 2 rescore with v4 component ==="
T rescore python -u code/scripts/slr_rescore_v3.py --tag v4
echo "[D] COMPLETE"
