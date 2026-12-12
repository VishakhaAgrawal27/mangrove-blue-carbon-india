#!/bin/bash
# P41 job A2: rebuild the v4 carbon maps with the soil-gap fill (F-087; fill list in params_v4.yaml), with the v3
# rebuild gate G2 at every site, and check per site: filled px = diag_soc_gap n_U at fill sites (0 elsewhere),
# soil = covered-only + filled, total = biomass + soil, rasters open. Overwrites only the job-A v4 carbon outputs.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=12000M
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/v4_a2_carbon_%j.out
#SBATCH --job-name=mng_v4a2
set -euo pipefail
PROJ="${MANGROVE_ROOT:-/scratch/your_username/mangrove}"
export MANGROVE_ROOT="$PROJ" MANGROVE_PATHS__SCRATCH_ROOT="$PROJ"
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src" OMP_NUM_THREADS=4 GDAL_NUM_THREADS=4 TMPDIR=/ssd_scratch/your_username/mangrove_tmp/tmp
cd "$PROJ"
f=$(df --output=avail -BG "$PROJ" | tail -1 | tr -dc 0-9); [ "$f" -ge 2 ] || { echo "[A2] STOP: ${f} GB free"; exit 3; }
/usr/bin/time -f "[peak] carbon_v4: %M kB, %e s" python -u code/scripts/carbon_total_v4.py --params code/config/params_v4.yaml --tag v4
python - <<'PY'
import json, rasterio, sys
sys.path.insert(0, "code/src"); from mangrove import params as PM
P = PM.Params("code/config/params_v4.yaml")
c = json.load(open("outputs/sdm/carbon_total_v4.json"))["sites"]; d = json.load(open("outputs/sdm/diag_soc_gap.json"))
bad = []
for s, r in c.items():
    ok = r["gate_v3_rebuild"]["pass"]
    ok &= r["filled_px"] == (d[s]["n_U"] if P.fills(s) else 0)
    ok &= abs(r["soc_MtC"] - r["soc_covered_only_MtC"] - r["soc_filled_MtC"]) < 1e-6
    ok &= abs(r["total_MtC"] - r["biomass_c_MtC"] - r["soc_MtC"]) < 1e-3
    for f in [f"outputs/carbon/carbon_total_v4_{s}_2025.tif", f"outputs/carbon/soc_sd_v4_{s}_2025.tif"] + \
             ([f"outputs/carbon/soc_filled_v4_{s}_2025.tif"] if P.fills(s) else []):
        with rasterio.open(f) as x: x.read(1, window=((0, 1), (0, 1)))
    print(f"[A2] {s:13s} fill={P.fills(s)} filled_px={r['filled_px']} soc={r['soc_MtC']:.3f} (covered {r['soc_covered_only_MtC']:.3f}) total={r['total_MtC']:.3f} {'OK' if ok else 'FAIL'}")
    if not ok: bad.append(s)
print("[A2]", "ALL CHECKS PASS" if not bad else f"FAIL {bad}")
sys.exit(1 if bad else 0)
PY
echo "[A2] COMPLETE"
