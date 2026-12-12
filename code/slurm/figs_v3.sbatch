#!/bin/bash
# Revision-3 figures (3, 6, 7, 8). 1) Render each from the v2 inputs into a scratch folder and require
# pixel-identical agreement with the delivered PNG (Figure 3: drawn-data agreement, see below). 2) Only then
# render from v3 into paper/figures.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 6
#SBATCH --mem=18000M
#SBATCH --time=0-03:00:00
#SBATCH --output=logs/figs_v3_%j.out
#SBATCH --job-name=mng_figs
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"; source .venv/bin/activate; export PYTHONPATH="$PROJ/code/src"
cd "$PROJ/paper"
P=$PROJ/paper/figures/_parity_v2; mkdir -p $P
render(){  # $1 tag, $2 outdir
  MANGROVE_RUN_TAG=$1 MANGROVE_FIG_OUT=$2 /usr/bin/time -f "[peak] pubfig $1: %M kB %e s" python -u pubfig.py carbon_pool tidal_scatter riskcurve_national
  MANGROVE_RUN_TAG=$1 MANGROVE_FIG_OUT=$2 /usr/bin/time -f "[peak] maps $1: %M kB %e s" python -u -c "import figs_maps as F; F.fig_squeeze_maps()"
}
echo "[figs] === 1 parity render (v2) ==="; render v2 $P
python - <<'PY'
import sys, numpy as np
from PIL import Image
P="/scratch/your_username/mangrove/paper/figures"
bad=[]
# Figure 3 as delivered is the original report's image (md5 e1493a38..., = Mangrove_Thesis.docx rId41.png), not an
# output of this code, so it cannot be pixel-identical (canvas 2614x1763 vs 2617x1767 from tight-bbox cropping).
# Its gate is the drawn data instead: same bars, each soil/biomass segment within 3 px, canvas within 5 px.
def bars(path):
    a=np.asarray(Image.open(path).convert("RGB")).astype(int)
    green=(np.abs(a-[0,158,115]).sum(2)<40); gray=(np.abs(a-[112,112,112]).sum(2)<20)
    xs=np.where((green|gray).sum(0)>0)[0]
    gs=[g for g in np.split(xs,np.where(np.diff(xs)>3)[0]+1) if len(g)>100]
    return a.shape,[(int(gray[:,g[len(g)//2]].sum()),int(green[:,g[len(g)//2]].sum())) for g in gs]
(sa,ba),(sb,bb)=bars(f"{P}/fig_carbon_pool.png"),bars(f"{P}/_parity_v2/fig_carbon_pool.png")
d=max(abs(x-y) for p,q in zip(ba,bb) for x,y in zip(p,q)) if len(ba)==len(bb) else None
ok=len(ba)==len(bb)==6 and d<=3 and abs(sa[0]-sb[0])<=5 and abs(sa[1]-sb[1])<=5
print(f"[figs] fig_carbon_pool: canvas {sa} vs {sb}, bars {ba} vs {bb}, max segment diff {d} px, data-parity={ok}")
if not ok: bad.append("fig_carbon_pool")
for f in ["fig_squeeze_maps","fig_tidal_scatter","fig_riskcurve_national"]:
    a=np.asarray(Image.open(f"{P}/{f}.png")); b=np.asarray(Image.open(f"{P}/_parity_v2/{f}.png"))
    same = a.shape==b.shape and np.array_equal(a,b)
    d = None if a.shape!=b.shape else int(np.abs(a.astype(int)-b.astype(int)).max())
    print(f"[figs] {f}: shape {a.shape} vs {b.shape}, pixel-identical={same}, max |diff|={d}")
    if not same: bad.append(f)
if bad: sys.exit(f"[figs] PARITY FAIL: {bad}")
print("[figs] PARITY PASS")
PY
echo "[figs] === 2 render v3 ==="; render v3 $PROJ/paper/figures
echo "[figs] COMPLETE"
