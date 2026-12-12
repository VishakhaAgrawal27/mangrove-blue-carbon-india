#!/bin/bash
# ConvLSTM training (Module 4) — needs a GPU and may exceed 6h, so MUST be sbatch.
# QoS=medium MaxWall is 4 days; GTX 1080 Ti has 11 GB (AMP + small batch in config).
# Resume-safe: per-epoch checkpoints to scratch + Drive; resubmit to continue.
#
#   sbatch slurm/gpu_convlstm.sbatch <site_key>
#
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH --gres=gpu:1
#SBATCH -c 8                        # 4 concurrent jobs x 8 = 32 CPU (fits the 40-core node w/ headroom)
#SBATCH --mem-per-cpu=2G
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/convlstm_%j.out
#SBATCH --job-name=mng_convlstm
set -euo pipefail

PROJ=/scratch/your_username/mangrove/code
cd "$PROJ"

# Recreate venv on this (possibly different) GPU node if absent — node-local scratch.
GPU=1 ./setup_env.sh
source .venv/bin/activate
export PYTHONPATH="$PROJ/src"
# Concurrency-safe manifest (4 GPU jobs write it at once) + hardened Drive (folder-ID root).
export MANGROVE_MANIFEST_MP=1
export MANGROVE_DRIVE_FOLDER_ID=1RA-fvV1O6T1jH0JSVv2sMySk98Sfmv5N

# One or more sites (default: all 7). Sites run sequentially on the single GPU; each is
# checkpoint/resume-safe and idempotent, so a timeout just needs a resubmit to continue.
SITES="${*:-sundarbans kachchh coringa bhitarkanika krishna muthupet pichavaram}"
echo "[slurm] node=$(hostname) gpu=$CUDA_VISIBLE_DEVICES sites=$SITES"
nvidia-smi -L || true

FAILED=""
for S in $SITES; do
  echo "[slurm] === ConvLSTM site: $S ==="
  # continue across sites (resume-safe) BUT record failures and exit non-zero — never a false "done".
  if ! python -u scripts/run_module4.py --site "$S" --train --project --project-years 2030 2040 2050; then
    echo "[slurm] site $S FAILED (continuing to next; resubmit to resume)"
    FAILED="$FAILED $S"
  fi
done
if [ -n "$FAILED" ]; then
  echo "[slurm] ConvLSTM FAILED sites:$FAILED" >&2
  exit 1
fi
echo "[slurm] all ConvLSTM sites done OK"
