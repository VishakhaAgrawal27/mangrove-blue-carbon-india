#!/bin/bash
# ACCOUNT-MIGRATION export job (P2 only) for the NEW Earth Engine account.
# Runs GEE exports on project `YOUR_GEE_PROJECT_ID` (fresh free noncommercial
# quota, NO billing) authenticated as a second Google account, landing exports in that
# account's Drive (rclone remote gdrive2:). Manifest-gated + idempotent: skips work already
# marked done, retries failed/missing only. Primary gdrive: and the 408 GiB stay untouched.
#
#   sbatch slurm/gee_export_v2.sbatch krishna muthupet pichavaram     # the 3 not-started sites
#   sbatch slurm/gee_export_v2.sbatch sundarbans kachchh             # retry the 4 failed exports
#
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 4
#SBATCH --mem-per-cpu=2G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/gee_export_v2_%j.out
#SBATCH --job-name=mng_exp_v2
set -euo pipefail

PROJ=/scratch/your_username/mangrove/code
cd "$PROJ"
./setup_env.sh
source .venv/bin/activate
export PYTHONPATH="$PROJ/src"
export PATH="$HOME/google-cloud-sdk/bin:$PATH"

# --- account-migration overrides (no source/config edits; reversible) ---
export MANGROVE_GEE__PROJECT=YOUR_GEE_PROJECT_ID
export MANGROVE_DRIVE__REMOTE=gdrive2:

if [ "$#" -lt 1 ]; then echo "usage: $0 <site> [site...]"; exit 2; fi
SITES_ARG="--sites $*"

echo "[slurm] v2 export: project=$MANGROVE_GEE__PROJECT drive=$MANGROVE_DRIVE__REMOTE sites=$*"
python -u -m mangrove.pipeline --phases P2 $SITES_ARG
echo "[slurm] v2 export phase complete"
