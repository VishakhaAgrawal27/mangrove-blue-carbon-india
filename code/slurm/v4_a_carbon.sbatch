#!/bin/bash
# P41 job A (light): Maxwell 95 % interval site windows (gates A/B) -> v4 carbon maps + soil SD (gate G2, every
# site) -> agb_correct parity with params_v3 (gate G4, exact). Pre-registered in
# paper/Prof_email_replies/prof_reply_5sep/02_verification/P41_v4_round.md. Writes only new files.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=12000M
#SBATCH --time=0-06:00:00
#SBATCH --output=logs/v4_a_carbon_%j.out
#SBATCH --job-name=mng_v4a
set -euo pipefail
PROJ="${MANGROVE_ROOT:-/scratch/your_username/mangrove}"
export MANGROVE_ROOT="$PROJ" MANGROVE_PATHS__SCRATCH_ROOT="$PROJ"
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src" OMP_NUM_THREADS=4 GDAL_NUM_THREADS=4
export TMPDIR=/ssd_scratch/your_username/mangrove_tmp/tmp; mkdir -p "$TMPDIR"
cd "$PROJ"
T(){ /usr/bin/time -f "[peak] $1: %M kB, %e s" "${@:2}"; }
need_gb(){ local f; f=$(df --output=avail -BG "$PROJ" | tail -1 | tr -dc 0-9)
  [ "$f" -ge "$1" ] || { echo "[A] STOP: /scratch has ${f} GB free, this step needs >= $1 GB"; exit 3; }
  echo "[A] /scratch free ${f} GB (need >= $1)"; }
S=outputs/sdm; Q=$S/_parity_v4; mkdir -p $Q

echo "[A] === 1 Maxwell site windows (gates A, B) ==="
need_gb 1
T clip python -u code/scripts/maxwell_bounds_clip.py

echo "[A] === 2 v4 carbon maps + soil SD (gate G2) ==="
need_gb 2
T carbon_v4 python -u code/scripts/carbon_total_v4.py --params code/config/params_v4.yaml --tag v4
python - <<'PY'
import json, rasterio
s = json.load(open("outputs/sdm/carbon_total_v4.json"))["sites"]
assert len(s) == 6 and all(v["gate_v3_rebuild"]["pass"] for v in s.values()), "G2 incomplete"
for k in s:
    for f in (f"outputs/carbon/carbon_total_v4_{k}_2025.tif", f"outputs/carbon/soc_sd_v4_{k}_2025.tif"):
        with rasterio.open(f) as r: r.read(1, window=((0, 1), (0, 1)))
print("[A] G2 PASS at all six sites; v4 rasters open")
PY

echo "[A] === 3 agb_correct parity with params_v3 (G4, exact) ==="
T agbcorr_parity python -u code/scripts/agb_correct.py --bounds $S/o4o5_bounds_v3_corrected.json \
   --factors-json $S/agb_factors_v3.json --carbon-tag v3 --params code/config/params_v3.yaml --out $Q/agb_corrected_v3_params.json
python code/scripts/parity_compare.py $S/agb_corrected_v3.json $Q/agb_corrected_v3_params.json --tol 0
echo "[A] COMPLETE"
