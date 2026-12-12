#!/bin/bash
# CPU modelling/synthesis (Modules 1,2,3 + carbon-at-risk). No GPU. May exceed 6h -> sbatch.
#   sbatch slurm/cpu_pipeline.sbatch
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 20
#SBATCH --mem-per-cpu=2G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/cpu_pipeline_%j.out
#SBATCH --job-name=mng_cpu
set -euo pipefail
PROJ=/scratch/your_username/mangrove/code
cd "$PROJ"
./setup_env.sh
source .venv/bin/activate
export PYTHONPATH="$PROJ/src"
python -u -m mangrove.pipeline --phases P4 P5 P6 "$@"
echo "[slurm] cpu modules (P4-P6) complete"
