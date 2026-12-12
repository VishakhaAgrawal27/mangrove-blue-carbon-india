#!/bin/bash
# Re-run P6 (cross-site MVI) for all 7 with the SLR NaN-filter fix + the fast coarse-grid cyclone KDE.
# MVI components are independent of carbon/AGB, so P5 is untouched. Loud failures (set -e).
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH --time=08:00:00
#SBATCH --output=logs/p6_rerun_%j.out
#SBATCH --job-name=mng_p6
set -euo pipefail
PROJ=/scratch/your_username/mangrove/code; cd "$PROJ"
./setup_env.sh; source .venv/bin/activate
export PYTHONPATH="$PROJ/src"
export MANGROVE_DRIVE_FOLDER_ID=1RA-fvV1O6T1jH0JSVv2sMySk98Sfmv5N
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 GDAL_NUM_THREADS=4
echo "[p6] === cross-site MVI all 7 (SLR fix + fast cyclone) ==="
python -u -m mangrove.pipeline --phases P6
echo "[p6] COMPLETE"
