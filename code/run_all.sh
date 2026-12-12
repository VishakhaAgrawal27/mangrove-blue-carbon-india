#!/bin/bash
# ============================================================================
#  MASTER SCRIPT — runs the ENTIRE mangrove pipeline end-to-end on Ada.
#
#  It submits an sbatch DEPENDENCY CHAIN (Ada-compliant: long jobs are sbatch,
#  GPU is requested explicitly, qos=medium limits respected):
#
#     J1 export (P0-P3)  ->  J2 cpu modules (P4-P6)  ->  J3 GPU ConvLSTM (P7, all sites)
#                                                         ->  J4 synthesis (P8)
#
#  Every job is idempotent + resume-safe, so re-running this script after any
#  failure/timeout continues from where it stopped. Nothing is recomputed.
#
#  Usage:
#     ./run_all.sh                 # full pipeline, all 7 sites, via SLURM
#     ./run_all.sh --sites sundarbans bhitarkanika
#     SUBMIT=0 ./run_all.sh        # dry-run: print the plan, submit nothing
#     LOCAL=1 ./run_all.sh         # run inline on THIS node (only for tiny/debug; ignores 6h cap)
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"
PROJ="$PWD"

# SLURM opens --output=logs/<job>.out relative to the submission dir BEFORE the job
# body runs; if logs/ is missing the job fails instantly with no log. Guarantee it here.
mkdir -p logs

SITES_ARG=""
if [ "${1:-}" = "--sites" ]; then shift; SITES_ARG="$*"; fi

# ---- 0. environment ----
echo "[run_all] setting up environment ..."
./setup_env.sh
source .venv/bin/activate
export PYTHONPATH="$PROJ/src"

# ---- 1. preflight: auth + disk + drive ----
echo "[run_all] preflight checks ..."
python - <<'PY'
import sys
from mangrove.config import load_config
from mangrove.gee_auth import credentials_present
from mangrove.diskutil import free_bytes, human
cfg = load_config()
print(f"  GEE project : {cfg.gee_project}")
print(f"  Drive       : {cfg.drive_remote}{cfg.drive_root}")
print(f"  scratch free: {human(free_bytes(cfg.raw['paths']['scratch_root']))}")
if not credentials_present():
    print("\n  ✗ NO EARTH ENGINE CREDENTIALS.")
    print("    Run once (account owner), then re-run this script:")
    print("        earthengine authenticate --quiet")
    print(f"    (project: {cfg.gee_project})")
    sys.exit(7)
print("  ✓ EE credentials present")
PY
auth_rc=$?
if [ $auth_rc -ne 0 ]; then exit $auth_rc; fi

# ---- LOCAL inline mode (debug only) ----
if [ "${LOCAL:-0}" = "1" ]; then
  echo "[run_all] LOCAL mode: running all phases inline (ignores 6h interactive cap — debug only)"
  python -u -m mangrove.pipeline --phases all ${SITES_ARG:+--sites $SITES_ARG}
  exit $?
fi

# ---- SLURM dependency chain ----
SUBMIT="${SUBMIT:-1}"
sub() { if [ "$SUBMIT" = "1" ]; then sbatch "$@" | awk '{print $4}'; else echo "DRYRUN"; echo "  would submit: sbatch $*" >&2; fi; }

echo "[run_all] submitting SLURM dependency chain ..."
J1=$(sub slurm/gee_export.sbatch ${SITES_ARG})
echo "  J1 export (P0-P3)      = $J1"
J2=$(sub --dependency=afterok:${J1} slurm/cpu_pipeline.sbatch ${SITES_ARG:+--sites $SITES_ARG})
echo "  J2 cpu modules (P4-P6) = $J2  (after J1)"
J3=$(sub --dependency=afterok:${J2} slurm/gpu_convlstm.sbatch ${SITES_ARG})
echo "  J3 GPU ConvLSTM (P7)   = $J3  (after J2)"
J4=$(sub --dependency=afterok:${J3} slurm/synthesis.sbatch ${SITES_ARG:+--sites $SITES_ARG})
echo "  J4 synthesis (P8)      = $J4  (after J3)"

cat <<EOF

[run_all] Chain submitted. Monitor with:
    squeue -u \$USER
    tail -f logs/gee_export_${J1}.out
Progress/state: PROGRESS.md, code/data/manifest.json (mirrored to Drive).
All deliverables land in gdrive:mangrove-project/outputs and outputs/.
Re-run ./run_all.sh anytime to resume after a timeout — completed work is skipped.
EOF
