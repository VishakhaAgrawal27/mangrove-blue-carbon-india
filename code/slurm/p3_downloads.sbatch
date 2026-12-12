#!/bin/bash
# P3 manual downloads ONLY (CMIP6 ESGF zos/zostoga/tos + NEX-GDDP ssp126 + Maxwell SOC + IBTrACS/PSMSL).
# No Earth Engine (P3 needs no EE -> needs_ee=False), no GPU. Network-flaky (ESGF/NCCS), so sbatch not
# the 6h srun cap; idempotent + resume-safe (manifest-gated, download_file resumes .part) -> just
# resubmit to continue. Each source is fault-isolated (one failing source never aborts the others).
#
#   sbatch slurm/p3_downloads.sbatch
#
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 8                        # headroom for ~8 concurrent download threads + rclone pushes
#SBATCH --mem-per-cpu=4G            # cmip6 chunk-concat (xarray) is memory-heavy -> 32G total
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/p3_%j.out
#SBATCH --job-name=mng_p3
set -euo pipefail

PROJ=/scratch/your_username/mangrove/code
cd "$PROJ"
./setup_env.sh
source .venv/bin/activate
export PYTHONPATH="$PROJ/src"

echo "[slurm] node=$(hostname) P3 manual downloads start $(date)"
python -u -m mangrove.pipeline --phases P3
echo "[slurm] P3 manual downloads complete $(date)"
