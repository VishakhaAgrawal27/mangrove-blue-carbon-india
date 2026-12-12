#!/bin/bash
# Five-component leakage bound (Table 4 rows A and B), where sensitivity carries its largest weight.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 8
#SBATCH --mem=36G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/sens_cfgab_%j.out
#SBATCH --job-name=mng_scab
set -euo pipefail
PROJ=/scratch/your_username/mangrove
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src"; export OMP_NUM_THREADS=8
cd "$PROJ"
python -u code/scripts/sensitivity_leakage_config_a.py
echo "[scab] COMPLETE"
