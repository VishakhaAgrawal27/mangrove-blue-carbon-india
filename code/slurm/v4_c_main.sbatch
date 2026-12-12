#!/bin/bash
# P41 job C: the v4 run (params_v4.yaml; AR6 + platform VLM grid; v4 carbon maps; Maxwell soil SD; geodesic pixel
# area). Same chain and models as d_v3: projection x6 (rasters for the Figure 6 sites) -> bounds -> agb_correct
# (factors re-based in v3, unchanged by CF/root:shoot) -> horizons -> tidal -> stock check G5. New *_v4* files only.
# Each step skips if its output exists, so a resubmission after a failure costs only the failed step.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 20
#SBATCH --mem=60000M
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/v4_c_main_%j.out
#SBATCH --job-name=mng_v4c
set -euo pipefail
PROJ="${MANGROVE_ROOT:-/scratch/your_username/mangrove}"
export MANGROVE_ROOT="$PROJ" MANGROVE_PATHS__SCRATCH_ROOT="$PROJ"
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src" OMP_NUM_THREADS=20 GDAL_NUM_THREADS=20
export TMPDIR=/ssd_scratch/your_username/mangrove_tmp/tmp; mkdir -p "$TMPDIR"
cd "$PROJ"
T(){ /usr/bin/time -f "[peak] $1: %M kB, %e s" "${@:2}"; }
need_gb(){ local f; f=$(df --output=avail -BG "$PROJ" | tail -1 | tr -dc 0-9)
  [ "$f" -ge "$1" ] || { echo "[C] STOP: /scratch has ${f} GB free, need >= $1 GB"; exit 3; }; echo "[C] /scratch free ${f} GB"; }
jcheck(){ python -c "import json,sys; json.load(open(sys.argv[1]))" "$1" || { echo "[C] unreadable $1"; exit 4; }; }
S=outputs/sdm; P4=code/config/params_v4.yaml
A="--anchors-json $S/rslr_grid_v4.json --rslr-persite-json $S/rslr_grid_owncell_v4.json"
CT="--carbon-tag v4 --agb-tag v3 --params $P4"

echo "[C] === 1 projection, six sites ==="
need_gb 1
for s in muthupet krishna kachchh bhitarkanika coringa sundarbans; do
  [ -f $S/sdm_projection_v4_$s.json ] && { echo "[C] $s projection exists -- skipped"; continue; }
  case $s in muthupet|krishna|sundarbans) W=--write-rasters;; *) W=;; esac
  T proj_$s python -u code/scripts/sdm_projection_v2.py --site $s $A --tag v4 --carbon-tag v4 --params $P4 $W
  jcheck $S/sdm_projection_v4_$s.json
done
echo "[C] === 2 bounds ==="
[ -f $S/o4o5_bounds_v4_corrected.json ] || T bounds python -u code/scripts/o4o5_bounds_v2.py --mode corrected $A $CT \
     --out $S/o4o5_bounds_v4_corrected.json
jcheck $S/o4o5_bounds_v4_corrected.json
echo "[C] === 3 agb_correct ==="
[ -f $S/agb_corrected_v4.json ] || T agbcorr python -u code/scripts/agb_correct.py --bounds $S/o4o5_bounds_v4_corrected.json \
     --factors-json $S/agb_factors_v3.json $CT --out $S/agb_corrected_v4.json
jcheck $S/agb_corrected_v4.json
echo "[C] === 4 horizons ==="
[ -f $S/o4o5_horizons_v4.json ] || T horizons python -u code/scripts/o4o5_horizons.py --ensemble \
     --rslr $S/rslr_grid_owncell_v4.json --factors $S/agb_corrected_v4.json $CT --out $S/o4o5_horizons_v4.json
jcheck $S/o4o5_horizons_v4.json
echo "[C] === 5 tidal ==="
[ -f $S/o4o5_tidal_v4.json ] || T tidal python -u code/scripts/o4o5_tidal.py --rslr $S/rslr_grid_owncell_v4.json \
     --horizons $S/o4o5_horizons_v4.json --factors $S/agb_corrected_v4.json $CT --out $S/o4o5_tidal_v4.json
jcheck $S/o4o5_tidal_v4.json
echo "[C] === 6 G5 stock check ==="
python - <<'PY'
# agb_correct's v4 stocks (reading maps through _reproj, same-grid direct) must equal the direct per-pixel sums that
# carbon_total_v4.py wrote with the same parameters (biomass C before the AGB factor, and SOC)
import json
a = json.load(open("outputs/sdm/agb_corrected_v4.json"))["sites"]; c = json.load(open("outputs/sdm/carbon_total_v4.json"))["sites"]
bad = []
for s in c:
    gb, gs = a[s]["biomass_stock_MtC"]["raw_floor"], a[s]["soc_stock_MtC"]
    eb, es = c[s]["biomass_c_MtC"], c[s]["soc_MtC"]
    ok = abs(gb - eb) <= 0.0011 and abs(gs - es) <= 0.0011          # agb_correct rounds to 3 dp
    print(f"[G5] {s:13s} biomass {gb:.3f} vs {eb:.4f} | SOC {gs:.3f} vs {es:.4f} {'OK' if ok else 'MISMATCH'}")
    if not ok: bad.append(s)
print("[G5]", "PASS" if not bad else f"FAIL {bad}")
PY
echo "[C] COMPLETE"
