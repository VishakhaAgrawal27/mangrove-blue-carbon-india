#!/bin/bash
# Figure 7 on the corrected basis. PARITY first: default inputs must reproduce the published
# o4o5_tidal.json exactly. Then CORRECTED: per-site sea level on the tidal-frame axis, and the
# relative-niche axis read from o4o5_horizons_v2.json (six-member ensemble, same per-site grid), so
# both axes share one increment per site/scenario/year -- the basis of Tables 5 and 6.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=0-06:00:00
#SBATCH --output=logs/tidal_v2_%j.out
#SBATCH --job-name=mng_tidal
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src"; export OMP_NUM_THREADS=4 GDAL_NUM_THREADS=4
cd "$PROJ"
echo "[tidal] === 1/2 PARITY (published inputs) ==="
python -u code/scripts/o4o5_tidal.py --out outputs/sdm/o4o5_tidal_parity.json
echo "[tidal] === 2/2 CORRECTED (per-site sea level, corrected horizons) ==="
python -u code/scripts/o4o5_tidal.py --rslr outputs/sdm/rslr_grid_persite.json \
    --horizons outputs/sdm/o4o5_horizons_v2.json --factors outputs/sdm/agb_corrected_v2.json \
    --out outputs/sdm/o4o5_tidal_v2.json
echo "[tidal] COMPLETE"
