#!/bin/bash
# P8 synthesis — carbon-at-risk, priority, figures, report. CPU-only, short.
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem-per-cpu=2G
#SBATCH --time=06:00:00
#SBATCH --output=logs/synthesis_%j.out
#SBATCH --job-name=mng_synth
set -euo pipefail
PROJ=/scratch/your_username/mangrove/code
cd "$PROJ"
./setup_env.sh
source .venv/bin/activate
export PYTHONPATH="$PROJ/src"
python -u -m mangrove.pipeline --phases P8 "$@"
echo "[slurm] synthesis complete"
