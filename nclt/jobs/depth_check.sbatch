#!/bin/bash
# Compares each splat's rendered depth with the lidar on the summer query photos (nclt/analysis/depth_check.py).
# Default: the clean A map and the original A map, so the two can be compared:
#   sbatch nclt/jobs/depth_check.sbatch
# Other stretches:   DEPTH_STRETCHES="B_bapc B" sbatch nclt/jobs/depth_check.sbatch
# Quick test:        MAX_PHOTOS=10 sbatch nclt/jobs/depth_check.sbatch
# Lidar pulled into your own folder (3_pull_velodyne.sbatch with VELODYNE_ROOT=lidar):
#                    LIDAR_DIR=lidar/stretch_A/velodyne/2012-08-04 sbatch nclt/jobs/depth_check.sbatch
# A tagged splat (5_train_splat.sbatch with SPLAT_TAG), e.g. the depth-loss one:
#                    DEPTH_STRETCHES=A_bapc SPLAT_TAG=depth LIDAR_DIR=... sbatch nclt/jobs/depth_check.sbatch
#                    -> results/depth_check/stretch_A_bapc_depth/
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

source nclt/jobs/ensure_lightglue.sh

for stretch in ${DEPTH_STRETCHES:-A_bapc A}; do
    export STRETCH=$stretch
    source nclt/config.sh
    echo "=== stretch $stretch: $(latest_checkpoint)"
    python -u nclt/analysis/depth_check.py --checkpoint "$(latest_checkpoint)" --backend "$NB_BACKEND" \
        --output "results/depth_check/stretch_$stretch${SPLAT_TAG:+_$SPLAT_TAG}"${MAX_PHOTOS:+--max_photos $MAX_PHOTOS} ${LIDAR_DIR:+--lidar_dir $LIDAR_DIR}
done
echo "PIPELINE COMPLETE"
