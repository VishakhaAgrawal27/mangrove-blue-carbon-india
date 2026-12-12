#!/bin/bash
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 6
#SBATCH --mem=40G
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/mvi_multiwindow_%j.out
#SBATCH --job-name=mng_mwin
set -euo pipefail
cd /scratch/your_username/mangrove
source code/.venv/bin/activate
echo "START $(date) node=$(hostname)"
python code/scripts/mvi_multiwindow.py
echo "END $(date)"
