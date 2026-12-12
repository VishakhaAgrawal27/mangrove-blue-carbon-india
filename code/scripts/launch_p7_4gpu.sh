#!/bin/bash
# Launch P7 (ConvLSTM projection) across ALL 4 GPUs of gnode068, not 1.
# The 7 site-models are independent, so we submit 4 concurrent single-GPU jobs (QoS medium allows
# 4 running + gpu:4), partitioned to balance wall-clock (the two huge sites get their own GPU).
# Each job: gpu:1, manifest cross-process-safe (flock), checkpoint/resume-safe. ~4x faster than the
# default single-GPU sequential run.
#
#   bash scripts/launch_p7_4gpu.sh
#
# Prereq: P5 carbon complete (ConvLSTM uses AGB as an input channel). Re-run to resume any timed-out job.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "[p7] submitting 4 concurrent single-GPU ConvLSTM jobs (one site-group per GPU):"
sbatch slurm/gpu_convlstm.sbatch sundarbans                          # GPU 0 — largest site alone
sbatch slurm/gpu_convlstm.sbatch kachchh                            # GPU 1 — 2nd largest alone
sbatch slurm/gpu_convlstm.sbatch coringa krishna                    # GPU 2 — two mid/small
sbatch slurm/gpu_convlstm.sbatch bhitarkanika muthupet pichavaram   # GPU 3 — three small

echo "[p7] queued. live view:"
squeue -u "$USER" -o "%.10i %.10T %.4C %.10b %j" | grep -E "convlstm|JOBID" || true
echo "[p7] all 4 GPUs of gnode068 will be in use once they start (gres=gpu:4)."
