#!/bin/bash
# P5 (carbon) + P6 (cross-site MVI) for all 7 sites, DISK-BOUNDED.
# The two large AOIs (Sundarbans 88 GB, Kachchh 40 GB) are stored on Drive as GEE export shards;
# ensure_local reassembles them on demand (rasterio.merge), caches the merged stack back to Drive,
# and MANGROVE_EVICT_FEATURES=1 deletes each year's local stack once its carbon is durably on Drive.
# Net: Drive = source of truth + results; Ada /scratch footprint stays ~1-2 stacks (~10-20 GB), not 128 GB.
#   sbatch slurm/p5p6_evict.sbatch
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 12
#SBATCH --mem=90G                        # total (not per-cpu: node max-mem-per-cpu ~3.2G) for the merge
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/p5p6_evict_%j.out
#SBATCH --job-name=mng_p5p6
set -euo pipefail
PROJ=/scratch/your_username/mangrove/code
cd "$PROJ"
./setup_env.sh
source .venv/bin/activate
export PYTHONPATH="$PROJ/src"
export MANGROVE_EVICT_FEATURES=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GDAL_NUM_THREADS=4
python -u -m mangrove.pipeline --phases P5 P6 "$@"
echo "[slurm] P5+P6 (disk-bounded) complete"
