#!/bin/bash
# Compares each splat's rendered depth with the lidar on the summer query photos (nclt/analysis/depth_check.py).
# Default: the clean A map and the original A map, so the two can be compared:
#   sbatch nclt/jobs/depth_check.sbatch
# Other stretches:   DEPTH_STRETCHES="B_bapc B" sbatch nclt/jobs/depth_check.sbatch
# Quick test:        MAX_PHOTOS=10 sbatch nclt/jobs/depth_check.sbatch
# -> results/depth_check/stretch_<S>/summary.json, photos.json, vis/
#SBATCH --job-name=depth-check
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate.sh
unset DISPLAY WAYLAND_DISPLAY
export MPLBACKEND=Agg

for stretch in ${DEPTH_STRETCHES:-A_bapc A}; do
    export STRETCH=$stretch
    source nclt/config.sh
    echo "=== stretch $stretch: $(latest_checkpoint)"
    python -u nclt/analysis/depth_check.py --checkpoint "$(latest_checkpoint)" --backend "$NB_BACKEND" \
        --output "results/depth_check/stretch_$stretch" ${MAX_PHOTOS:+--max_photos $MAX_PHOTOS}
done
echo "PIPELINE COMPLETE"
