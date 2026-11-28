#!/bin/bash
# Exports the splat in SPLAT_DIR to splat.ply in the same folder, for viewing in a splat viewer.
# Submit from the repo folder:  sbatch nclt/jobs/export_ply.sbatch
#SBATCH --job-name=nclt-export-ply
#SBATCH --account=rob498_rob598s002f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate.sh
source nclt/config.sh
export NERFBASELINES_BACKEND=python

OUT="${PLY_OUT:-$SPLAT_DIR/splat.ply}"
python -u nclt/export_ply.py "$SPLAT_DIR/checkpoint-30000" "$OUT"
echo "EXPORT COMPLETE: $OUT"
