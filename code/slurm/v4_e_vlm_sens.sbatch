#!/bin/bash
# P41 job E: land-motion sensitivity. Same v4 run with all-low and all-high site VLM (params_v4.yaml 'sensitivity'
# block; grids rslr_grid_owncell_v4vlmlo/hi.json): bounds -> agb_correct -> horizons. Everything else as job C.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 20
#SBATCH --mem=60000M
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/v4_e_vlm_sens_%j.out
#SBATCH --job-name=mng_v4e
set -euo pipefail
PROJ="${MANGROVE_ROOT:-/scratch/your_username/mangrove}"
export MANGROVE_ROOT="$PROJ" MANGROVE_PATHS__SCRATCH_ROOT="$PROJ"
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src" OMP_NUM_THREADS=20 GDAL_NUM_THREADS=20
export TMPDIR=/ssd_scratch/your_username/mangrove_tmp/tmp; mkdir -p "$TMPDIR"
cd "$PROJ"
T(){ /usr/bin/time -f "[peak] $1: %M kB, %e s" "${@:2}"; }
f=$(df --output=avail -BG "$PROJ" | tail -1 | tr -dc 0-9); [ "$f" -ge 1 ] || { echo "[E] STOP: ${f} GB free"; exit 3; }
S=outputs/sdm; CT="--carbon-tag v4 --agb-tag v3 --params code/config/params_v4.yaml"
# E_TAGS selects the case(s); unset runs both. Split into one job per case (2026-10-29): both in one job need
# ~11.5 h against a 10 h limit at the measured v4 step times.
for t in ${E_TAGS:-v4vlmlo v4vlmhi}; do
  A="--anchors-json $S/rslr_grid_$t.json --rslr-persite-json $S/rslr_grid_owncell_$t.json"
  echo "[E] === $t bounds ==="
  [ -f $S/o4o5_bounds_${t}_corrected.json ] || T bounds_$t python -u code/scripts/o4o5_bounds_v2.py --mode corrected $A $CT \
       --out $S/o4o5_bounds_${t}_corrected.json
  echo "[E] === $t agb_correct ==="
  [ -f $S/agb_corrected_$t.json ] || T agbcorr_$t python -u code/scripts/agb_correct.py --bounds $S/o4o5_bounds_${t}_corrected.json \
       --factors-json $S/agb_factors_v3.json $CT --out $S/agb_corrected_$t.json
  echo "[E] === $t horizons ==="
  [ -f $S/o4o5_horizons_$t.json ] || T horizons_$t python -u code/scripts/o4o5_horizons.py --ensemble \
       --rslr $S/rslr_grid_owncell_$t.json --factors $S/agb_corrected_$t.json $CT --out $S/o4o5_horizons_$t.json
done
echo "[E] COMPLETE"
