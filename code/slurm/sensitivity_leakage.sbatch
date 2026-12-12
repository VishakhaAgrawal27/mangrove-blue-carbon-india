#!/bin/bash
# Bound the temporal overlap in the ecological-sensitivity component (F-032 / F-047).
# Rebuilds the component on 2000-2020 only -- no post-outcome information -- beside the original,
# so the validation can be re-run and the two compared. Landsat stacks stream from Drive one year
# at a time and are evicted immediately (~20 GiB never lands on scratch at once).
#   sbatch code/slurm/sensitivity_leakage.sbatch
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/sens_leak_%j.out
#SBATCH --job-name=mng_sens
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src"
export MANGROVE_DRIVE_FOLDER_ID=1RA-fvV1O6T1jH0JSVv2sMySk98Sfmv5N
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 GDAL_NUM_THREADS=4
cd "$PROJ"
python -u code/scripts/sensitivity_pre2020.py --end 2020
echo "[sens] COMPLETE"
