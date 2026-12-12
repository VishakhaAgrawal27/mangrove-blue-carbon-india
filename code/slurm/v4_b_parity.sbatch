#!/bin/bash
# P41 job B: parity of the edited O4/O5 scripts. Run with --params code/config/params_v3.yaml on the v3 inputs and
# compare every number with the v3 outputs (gate G4, pre-registered in 02_verification/P41_v4_round.md): exact
# comparison reported first, then the tolerance (<= 0.002 Mt C, drowned fraction <= 0.001) for MaxEnt fit jitter.
# Writes only outputs/sdm/_parity_v4/*. Same resources as d_v3 (bounds peaked 38.8 GB).
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 20
#SBATCH --mem=60000M
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/v4_b_parity_%j.out
#SBATCH --job-name=mng_v4b
set -uo pipefail
PROJ="${MANGROVE_ROOT:-/scratch/your_username/mangrove}"
export MANGROVE_ROOT="$PROJ" MANGROVE_PATHS__SCRATCH_ROOT="$PROJ"
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src" OMP_NUM_THREADS=20 GDAL_NUM_THREADS=20
export TMPDIR=/ssd_scratch/your_username/mangrove_tmp/tmp; mkdir -p "$TMPDIR"
cd "$PROJ"
T(){ /usr/bin/time -f "[peak] $1: %M kB, %e s" "${@:2}"; }
need_gb(){ local f; f=$(df --output=avail -BG "$PROJ" | tail -1 | tr -dc 0-9)
  [ "$f" -ge "$1" ] || { echo "[B] STOP: /scratch has ${f} GB free, need >= $1 GB"; exit 3; }; }
S=outputs/sdm; Q=$S/_parity_v4; mkdir -p $Q; need_gb 1
P3=code/config/params_v3.yaml
A="--anchors-json $S/rslr_grid_v3.json --rslr-persite-json $S/rslr_grid_owncell_v3.json"
TOL="--tol-key _MtC=0.002 --tol-key drowned_frac=0.001 --tol-key national=0.002 --ignore drowned_px"
cmp(){ echo "[B] --- $1: exact"; python code/scripts/parity_compare.py "$2" "$3" --tol 0 || true
       echo "[B] --- $1: pre-registered tolerance"; python code/scripts/parity_compare.py "$2" "$3" --tol 0 $TOL; }

echo "[B] === bounds (params_v3) ==="
T bounds python -u code/scripts/o4o5_bounds_v2.py --mode corrected $A --carbon-tag v3 --params $P3 \
   --out $Q/o4o5_bounds_v3_params.json && cmp bounds $S/o4o5_bounds_v3_corrected.json $Q/o4o5_bounds_v3_params.json
echo "[B] === horizons (params_v3) ==="
T horizons python -u code/scripts/o4o5_horizons.py --ensemble --rslr $S/rslr_grid_owncell_v3.json \
   --factors $S/agb_corrected_v3.json --carbon-tag v3 --params $P3 --out $Q/o4o5_horizons_v3_params.json \
   && cmp horizons $S/o4o5_horizons_v3.json $Q/o4o5_horizons_v3_params.json
echo "[B] === tidal (params_v3) ==="
T tidal python -u code/scripts/o4o5_tidal.py --rslr $S/rslr_grid_owncell_v3.json --horizons $S/o4o5_horizons_v3.json \
   --factors $S/agb_corrected_v3.json --carbon-tag v3 --params $P3 --out $Q/o4o5_tidal_v3_params.json \
   && cmp tidal $S/o4o5_tidal_v3.json $Q/o4o5_tidal_v3_params.json
echo "[B] COMPLETE"
