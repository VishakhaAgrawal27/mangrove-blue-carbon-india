#!/bin/bash
# GEE export + manual download phases (P1-P3). CPU-only but long-polling (export tasks
# can take hours), so sbatch rather than the 6h srun cap. No GPU requested.
#
#   sbatch slurm/gee_export.sbatch            # all sites, phases P1 P2 P3
#   sbatch slurm/gee_export.sbatch sundarbans
#
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem-per-cpu=2G
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/gee_export_%j.out
#SBATCH --job-name=mng_export
set -euo pipefail

PROJ=/scratch/your_username/mangrove/code
cd "$PROJ"
./setup_env.sh
source .venv/bin/activate
export PYTHONPATH="$PROJ/src"

SITES_ARG=""
if [ "$#" -ge 1 ]; then SITES_ARG="--sites $*"; fi

# EE auth must already be done once (earthengine authenticate) or a service account set.
# One-time clean re-export after the Float32-cast + operational-AOI-mask code change: ignore
# stale SUCCEEDED EE tasks from the old code (labels_*, gedi_*, s1_sundarbans_2017_JFM) so they
# re-export with the new masking. Manifest still gates already-recorded exports. Safe to keep on.
export MANGROVE_FORCE_REEXPORT=1
python -u -m mangrove.pipeline --phases P0 P1 P2 P3 $SITES_ARG
echo "[slurm] export phases complete"
