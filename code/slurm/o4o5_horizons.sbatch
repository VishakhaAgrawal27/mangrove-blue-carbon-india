#!/bin/bash
# O4/O5 extension: carbon-at-risk over the SSP x horizon grid (additive). ~60G for the big-site rasters.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/o4o5_horizons_%j.out
#SBATCH --job-name=mng_horizons
set -euo pipefail
cd /scratch/your_username/mangrove
source code/.venv/bin/activate
echo "START $(date) node=$(hostname)"
python code/scripts/o4o5_horizons.py
echo "END $(date) exit=$?"
