#!/bin/bash
# P39 B1/B2: biomass re-map with a consistent canopy-height predictor. Per-site gate (published method re-run
# now vs Table 3 and the published map) before the corrected maps are written. New *_v3* files only.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 8
# mem drives the CPU charge on this partition (MaxMemPerCPU=3000M): 64G forced CPUs/Task=22 and the job
# would not schedule. predict() is windowed at a fixed 1.5 GB block, so peak RSS is set by the block plus
# three full-raster float32/int8 arrays (1.43 GB at Sundarbans), NOT by a site's mangrove-pixel count.
#SBATCH --mem=48000M        # 48000M charges exactly 16 CPUs; 48G (49152M) rounds to 17
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/agb_remap_v3_%j.out
#SBATCH --job-name=mng_agbv3
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src"; export OMP_NUM_THREADS=8 GDAL_NUM_THREADS=8
cd "$PROJ"
/usr/bin/time -v python -u code/scripts/agb_remap_v3.py --sites "${SITES:-muthupet,krishna,coringa,bhitarkanika,kachchh,sundarbans}"
echo "[agbv3] COMPLETE"
