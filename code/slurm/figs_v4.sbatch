#!/bin/bash
# P41 paper step: Figures 3-8 on the v4 basis. 1) Render each from the v3 inputs into a temporary folder; every
# code-drawn figure must be pixel-identical to the delivered PNG in paper/figures (parity). 2) Only then render v4
# into paper/figures_v4; Figure 1 (study area) is copied unchanged. Figure 2 (workflow) is drawn by
# pubfig.fig_workflow with the v4 data list (fix round 2026-10-31: AR6 sea level, reference biomass added); the same
# code with the v3 tag draws the original layout (text anti-aliasing differs from the 10-14 file, nothing else).
# paper/figures (the v3 delivery) is never written.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 6
#SBATCH --mem=18000M
#SBATCH --time=0-03:00:00
#SBATCH --output=logs/figs_v4_%j.out
#SBATCH --job-name=mng_figs4
set -euo pipefail
PROJ="${MANGROVE_ROOT:-/scratch/your_username/mangrove}"
export MANGROVE_ROOT="$PROJ" MANGROVE_PATHS__SCRATCH_ROOT="$PROJ"
cd "$PROJ/code"; source .venv/bin/activate; export PYTHONPATH="$PROJ/code/src"
export TMPDIR=/ssd_scratch/your_username/mangrove_tmp/tmp; mkdir -p "$TMPDIR"
cd "$PROJ/paper"
P=/ssd_scratch/your_username/mangrove_tmp/figs_parity_v3; mkdir -p $P
V=$PROJ/paper/figures_v4; mkdir -p $V
render(){  # $1 tag, $2 outdir
  MANGROVE_RUN_TAG=$1 MANGROVE_FIG_OUT=$2 /usr/bin/time -f "[peak] pubfig $1: %M kB %e s" \
      python -u pubfig.py carbon_pool traj_cumulative tidal_scatter riskcurve_national
  MANGROVE_RUN_TAG=$1 MANGROVE_FIG_OUT=$2 /usr/bin/time -f "[peak] maps $1: %M kB %e s" \
      python -u -c "import figs_maps as F; F.fig_mvi_maps(); F.fig_squeeze_maps()"
}
echo "[figs] === 1 parity render (v3) ==="; render v3 $P
python - "$PROJ/paper/figures" "$P" <<'PY'
import sys, numpy as np
from PIL import Image
D, P = sys.argv[1], sys.argv[2]; bad = []
for f in ["fig_carbon_pool", "fig_mvi_maps", "fig_traj_cumulative", "fig_squeeze_maps", "fig_tidal_scatter",
          "fig_riskcurve_national"]:
    a = np.asarray(Image.open(f"{D}/{f}.png")); b = np.asarray(Image.open(f"{P}/{f}.png"))
    same = a.shape == b.shape and np.array_equal(a, b)
    d = None if a.shape != b.shape else int(np.abs(a.astype(int) - b.astype(int)).max())
    print(f"[figs] {f}: shape {a.shape} vs {b.shape}, pixel-identical={same}, max |diff|={d}")
    if not same:
        bad.append(f)
if bad:
    sys.exit(f"[figs] PARITY FAIL: {bad}")
print("[figs] PARITY PASS")
PY
echo "[figs] === 2 render v4 ==="; render v4 $V
cp -p "$PROJ/paper/figures/fig_studyarea.png" "$PROJ/paper/figures/fig_studyarea.pdf" $V/
MANGROVE_RUN_TAG=v4 MANGROVE_FIG_OUT=$V python -u pubfig.py workflow
ls -la $V
echo "[figs] COMPLETE"
