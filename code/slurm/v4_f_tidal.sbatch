#!/bin/bash
# P41 job F: tidal step only, after the owner-approved MSTR amendment (2026-10-30: Sundarbans 4.30 m, Muthupet
# 0.62 m, sourced in params_v4.yaml). Same command and inputs as job C step 5; MSTR is read by o4o5_tidal.py only.
# The previous o4o5_tidal_v4.json is kept in outputs/sdm/_superseded/ before this runs.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=16000M
#SBATCH --time=01:00:00
#SBATCH --output=logs/v4_f_tidal_%j.out
#SBATCH --job-name=mng_v4f
set -euo pipefail
PROJ="${MANGROVE_ROOT:-/scratch/your_username/mangrove}"
export MANGROVE_ROOT="$PROJ" MANGROVE_PATHS__SCRATCH_ROOT="$PROJ"
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src" OMP_NUM_THREADS=4 GDAL_NUM_THREADS=4
export TMPDIR=/ssd_scratch/your_username/mangrove_tmp/tmp; mkdir -p "$TMPDIR"
cd "$PROJ"
T(){ /usr/bin/time -f "[peak] $1: %M kB, %e s" "${@:2}"; }
f=$(df --output=avail -BG "$PROJ" | tail -1 | tr -dc 0-9); [ "$f" -ge 1 ] || { echo "[F] STOP: ${f} GB free"; exit 3; }
S=outputs/sdm; CT="--carbon-tag v4 --agb-tag v3 --params code/config/params_v4.yaml"
[ -f $S/_superseded/o4o5_tidal_v4_mstr_sb5.0_mu0.5.json ] || { echo "[F] STOP: previous output not preserved"; exit 5; }
echo "[F] === tidal (MSTR amended) ==="
T tidal python -u code/scripts/o4o5_tidal.py --rslr $S/rslr_grid_owncell_v4.json \
     --horizons $S/o4o5_horizons_v4.json --factors $S/agb_corrected_v4.json $CT --out $S/o4o5_tidal_v4.json
python -c "import json,sys; json.load(open(sys.argv[1]))" $S/o4o5_tidal_v4.json
echo "[F] COMPLETE"
