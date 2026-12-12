#!/bin/bash
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH --time=0-01:00:00
#SBATCH --output=logs/o4o5_tidal_%j.out
#SBATCH --job-name=mng_tidal
set -euo pipefail
cd /scratch/your_username/mangrove
source code/.venv/bin/activate
echo "START $(date) node=$(hostname)"
python -u code/scripts/o4o5_tidal.py
echo "END $(date)"
