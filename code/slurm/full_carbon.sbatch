#!/bin/bash
# Complete P5 carbon (all 7) + P6 cross-site MVI, DISK-BOUNDED, with Drive hardened (folder-ID root).
# Order: 5 small sites first (fast, single-file inputs on Drive) -> the 2 large sites ONE AT A TIME
# (P4 extent re-run + P5 carbon; feat_s2 reassembled from GEE shards once/year, reused P4->P5, then
# evicted) -> P6 cross-site MVI for all 7. Per-year eviction keeps the Ada footprint to ~1 big site
# (~90 GB peak), released as it goes; Drive = source of truth + results.
#   sbatch slurm/full_carbon.sbatch
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 12
#SBATCH --mem=60G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/full_carbon_%j.out
#SBATCH --job-name=mng_carbon
set -euo pipefail        # -e: a failed/OOM-killed step HALTS the chain (no false "COMPLETE")
PROJ=/scratch/your_username/mangrove/code
cd "$PROJ"
./setup_env.sh
source .venv/bin/activate
export PYTHONPATH="$PROJ/src"
export MANGROVE_EVICT_FEATURES=1
export MANGROVE_DRIVE_FOLDER_ID=1RA-fvV1O6T1jH0JSVv2sMySk98Sfmv5N
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GDAL_NUM_THREADS=4

echo "[full_carbon] === 5 small sites P5 (fast) ==="
python -u -m mangrove.pipeline --phases P5 --sites coringa bhitarkanika krishna muthupet pichavaram
echo "[full_carbon] === Sundarbans P4+P5 (reassemble shards, extent+carbon, evict) ==="
python -u -m mangrove.pipeline --phases P4 P5 --sites sundarbans
echo "[full_carbon] === Kachchh P4+P5 ==="
python -u -m mangrove.pipeline --phases P4 P5 --sites kachchh
echo "[full_carbon] === P6 cross-site MVI (all 7) ==="
python -u -m mangrove.pipeline --phases P6
echo "[full_carbon] COMPLETE"
