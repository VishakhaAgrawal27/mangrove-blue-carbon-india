#!/bin/bash
# P39 C3: rescore every published vulnerability number with the corrected SLR component (parity first).
# Needs outputs/vulnerability/mvi_slr_v3_<site>.tif from slr_component_v3.py. Writes slr_rescore_v3.json only.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --time=0-10:00:00
#SBATCH --output=logs/slr_rescore_v3_%j.out
#SBATCH --job-name=mng_slrv3
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src"; export OMP_NUM_THREADS=4
cd "$PROJ"
for s in sundarbans kachchh coringa bhitarkanika krishna muthupet; do
  [ -e outputs/vulnerability/mvi_slr_v3_${s}.tif ] || { echo "missing mvi_slr_v3_${s}.tif"; exit 1; }
done
python -u code/scripts/slr_rescore_v3.py
echo "[slrv3] COMPLETE"
