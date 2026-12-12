#!/bin/bash
# Re-run the two LARGE sites (Sundarbans, Kachchh) P4 extent + P5 carbon with CHUNKED (windowed)
# inference — bounds memory so they no longer OOM — then P6 cross-site MVI over all 7 sites.
# The 5 small sites already have clean carbon; this completes 7/7. Drive=truth, per-year eviction.
#   sbatch slurm/bigsites_p6.sbatch
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 12
#SBATCH --mem=64G                 # comfortable for extent-model train + windowed inference (no full-stack load)
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/bigsites_p6_%j.out
#SBATCH --job-name=mng_bigsites
set -euo pipefail                 # a failed/OOM step HALTS (loud) — no false COMPLETE
PROJ=/scratch/your_username/mangrove/code
cd "$PROJ"
./setup_env.sh
source .venv/bin/activate
export PYTHONPATH="$PROJ/src"
export MANGROVE_EVICT_FEATURES=1
export MANGROVE_DRIVE_FOLDER_ID=1RA-fvV1O6T1jH0JSVv2sMySk98Sfmv5N
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GDAL_NUM_THREADS=4

echo "[bigsites] === Sundarbans + Kachchh P4 extent + P5 carbon (chunked) ==="
python -u -m mangrove.pipeline --phases P4 P5 --sites sundarbans kachchh
echo "[bigsites] === P6 cross-site MVI (all 7) ==="
python -u -m mangrove.pipeline --phases P6
echo "[bigsites] COMPLETE (all 7 sites)"
