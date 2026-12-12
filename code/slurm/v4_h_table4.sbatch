#!/bin/bash
# P41 job H: Table 4 entropy and PCA (rows A, B) and row F rescored with the v4 SLR component (table4_rescore_v4.py).
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --partition=u22
#SBATCH --nodelist=gnode068
#SBATCH -c 8
#SBATCH --mem=32000M
#SBATCH --time=06:00:00
#SBATCH --output=logs/v4_h_table4_%j.out
#SBATCH --job-name=mng_v4h
set -euo pipefail
PROJ="${MANGROVE_ROOT:-/scratch/your_username/mangrove}"
export MANGROVE_ROOT="$PROJ" MANGROVE_PATHS__SCRATCH_ROOT="$PROJ"
cd "$PROJ/code"; source .venv/bin/activate
export PYTHONPATH="$PROJ/code/src" OMP_NUM_THREADS=8 GDAL_NUM_THREADS=8
export TMPDIR=/ssd_scratch/your_username/mangrove_tmp/tmp; mkdir -p "$TMPDIR"
cd "$PROJ"
f=$(df --output=avail -BG "$PROJ" | tail -1 | tr -dc 0-9); [ "$f" -ge 5 ] || { echo "[H] STOP: ${f} GB free"; exit 3; }
echo "[H] === table4_rescore_v4 --tag v4 ==="
/usr/bin/time -f "[peak] table4_rescore_v4: %M kB, %e s" python -u code/scripts/table4_rescore_v4.py --tag v4
python -c "import json,sys; json.load(open(sys.argv[1]))" outputs/sdm/table4_rescore_v4.json
echo "[H] COMPLETE"
