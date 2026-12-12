#!/bin/bash
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 6
#SBATCH --mem=40G
#SBATCH --time=0-01:00:00
#SBATCH --output=logs/mvi_loco_%j.out
#SBATCH --job-name=mng_loco
set -euo pipefail
cd /scratch/your_username/mangrove
source code/.venv/bin/activate
echo "START $(date) node=$(hostname)"
python -u code/scripts/mvi_loco.py
echo "END $(date)"
