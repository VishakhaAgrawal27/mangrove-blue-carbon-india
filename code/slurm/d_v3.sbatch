#!/bin/bash
# P39 step D: the combined re-run with own-cell sea level and the corrected biomass (pre-registered in
# P40_D_preregistration.md, sealed in the P39 log before submission). New *_v3* outputs only.
#   0 GATE: agb_correct's new --factors-json path must reproduce its default path (same environment) to within
#           3-dp factor rounding; default-vs-published drift is reported, not gated. Stops on failure.
#   1 sdm_projection_v2  x6 sites (own-cell R_s, carbon v3); rasters for the Figure 6 sites
#   2 o4o5_bounds_v2 --mode corrected   3 agb_correct (re-based factors)   4 o4o5_horizons   5 o4o5_tidal
# Each step skips if its output exists (resume after a failure costs only the failed step), and logs peak RSS.
# mem 30000M charges 10 cores under MaxMemPerCPU=3000 (what was free at submission); D peak is not yet measured.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
# 22081 (30000M) was OOM-killed in o4o5_bounds_v2 at Sundarbans (its first site) at 29.3 GiB after the six
# projections had finished (peak 9.4 GB); 60000M charges 20 units, what was free at resubmission.
#SBATCH -c 20
#SBATCH --mem=60000M
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/d_v3_%j.out
#SBATCH --job-name=mng_dv3
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src"; export OMP_NUM_THREADS=20 GDAL_NUM_THREADS=20
cd "$PROJ"
S=outputs/sdm; G=$S/_gate_d_v3; mkdir -p $G
T(){ /usr/bin/time -f "[peak] $1: %M kB, %e s" "${@:2}"; }
A="--anchors-json $S/rslr_grid_v3.json --rslr-persite-json $S/rslr_grid_owncell_v3.json"

echo "[D] === 0 GATE: agb_correct wiring ==="
if [ ! -f $G/PASS ]; then
  T gate_default python -u code/scripts/agb_correct.py --bounds $S/o4o5_bounds_v2_corrected.json --out $G/default.json
  T gate_file    python -u code/scripts/agb_correct.py --bounds $S/o4o5_bounds_v2_corrected.json \
                   --factors-json $S/agb_corrected_v2.json --out $G/file.json
  python - <<'PY'
import json, sys
def flat(d, p=""):
    if isinstance(d, dict):
        for k, v in d.items(): yield from flat(v, f"{p}/{k}")
    elif isinstance(d, (int, float)) and not isinstance(d, bool): yield p, float(d)
G = "outputs/sdm/_gate_d_v3"
dflt = dict(flat(json.load(open(f"{G}/default.json")))); fil = dict(flat(json.load(open(f"{G}/file.json"))))
pub = dict(flat(json.load(open("outputs/sdm/agb_corrected_v2.json"))))
def cmp(a, b):
    k = [x for x in b if x in a]
    rel = max(abs(a[x] - b[x]) / abs(b[x]) for x in k if abs(b[x]) > 1e-6)
    return len(k), rel, [x for x in b if x not in a]
n, rel, miss = cmp(fil, dflt); print(f"[gate] file-path vs default-path: {n} numbers, max rel {rel:.2e}, missing {len(miss)}")
n2, rel2, miss2 = cmp(dflt, pub); print(f"[gate] default-path vs published agb_corrected_v2.json: {n2} numbers, max rel {rel2:.2e} (drift, reported)")
if miss or rel > 5e-4:
    sys.exit("[gate] FAIL: the --factors-json path does not reproduce the default path")
open(f"{G}/PASS", "w").write(f"file-vs-default max rel {rel:.2e}; default-vs-published max rel {rel2:.2e}\n")
print("[gate] PASS")
PY
fi

echo "[D] === 1 projection, six sites ==="
for s in muthupet krishna kachchh bhitarkanika coringa sundarbans; do
  [ -f $S/sdm_projection_v3_$s.json ] && { echo "[D] $s projection exists -- skipped"; continue; }
  case $s in muthupet|krishna|sundarbans) W=--write-rasters;; *) W=;; esac
  T proj_$s python -u code/scripts/sdm_projection_v2.py --site $s $A --tag v3 --carbon-tag v3 $W
done

echo "[D] === 2 bounds ==="
[ -f $S/o4o5_bounds_v3_corrected.json ] || T bounds python -u code/scripts/o4o5_bounds_v2.py --mode corrected $A \
     --carbon-tag v3 --out $S/o4o5_bounds_v3_corrected.json
echo "[D] === 3 agb_correct ==="
[ -f $S/agb_corrected_v3.json ] || T agbcorr python -u code/scripts/agb_correct.py --bounds $S/o4o5_bounds_v3_corrected.json \
     --factors-json $S/agb_factors_v3.json --carbon-tag v3 --out $S/agb_corrected_v3.json
echo "[D] === 4 horizons ==="
[ -f $S/o4o5_horizons_v3.json ] || T horizons python -u code/scripts/o4o5_horizons.py --ensemble \
     --rslr $S/rslr_grid_owncell_v3.json --factors $S/agb_corrected_v3.json --carbon-tag v3 --out $S/o4o5_horizons_v3.json
echo "[D] === 5 tidal ==="
[ -f $S/o4o5_tidal_v3.json ] || T tidal python -u code/scripts/o4o5_tidal.py --rslr $S/rslr_grid_owncell_v3.json \
     --horizons $S/o4o5_horizons_v3.json --factors $S/agb_corrected_v3.json --carbon-tag v3 --out $S/o4o5_tidal_v3.json
echo "[D] COMPLETE"
