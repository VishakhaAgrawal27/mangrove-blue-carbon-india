#!/bin/bash
# CONSISTENCY RE-RUN: bring all 7 sites to one uniform state with the FINAL code.
# - Big sites (Sundarbans/Kachchh) P4+P5 are already done with final code -> idempotent SKIP (no re-download).
# - The 5 small sites' P4+P5 re-run with final code: windowed inference, clipped carbon, recorded skips,
#   no stale files, and the new AGB threshold-grouping (krishna pooled into coringa -> combined model).
# - P6 cross-site MVI re-runs for ALL 7 (ndvi_trend_start fixed to 2000 -> no wasted not-found pulls).
#   sbatch slurm/consistency_rerun.sbatch
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 12
#SBATCH --mem=60G                 # small-site modelling is light; P6 sensitivity stacks 26 Landsat yrs/site
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/consistency_%j.out
#SBATCH --job-name=mng_consist
set -euo pipefail                 # loud: any failed/OOM step halts (no false COMPLETE)
PROJ=/scratch/your_username/mangrove/code
cd "$PROJ"
./setup_env.sh
source .venv/bin/activate
export PYTHONPATH="$PROJ/src"
export MANGROVE_EVICT_FEATURES=1
export MANGROVE_DRIVE_FOLDER_ID=1RA-fvV1O6T1jH0JSVv2sMySk98Sfmv5N
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GDAL_NUM_THREADS=4

echo "[consistency] === P4 P5 P6 for all 7 (big sites skip; small sites re-run; P6 cross-site) ==="
python -u -m mangrove.pipeline --phases P4 P5 P6
echo "[consistency] COMPLETE — all 7 sites uniform"
