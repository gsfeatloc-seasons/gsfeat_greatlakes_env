#!/bin/bash
# Lidar depth targets for every map photo of a stretch (nclt/mapping/build_depth_targets.py), for training a splat
# with depth loss (5_train_splat.sbatch with DEPTH_TARGETS). CPU only, a few minutes.
#   STRETCH=A_bapc LIDAR_DIR=lidar/stretch_A/velodyne/2012-08-04 sbatch nclt/jobs/depth_targets.sbatch
#   -> lidar/depth_targets/stretch_A_bapc/<photo>.npz and stats.json
#SBATCH --job-name=depth-targets
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate.sh
source nclt/config.sh

python -u nclt/mapping/build_depth_targets.py --dataset "$STRETCH_DIR/dataset/$MAP_SESSION" \
    --lidar_dir "${LIDAR_DIR:-$STRETCH_DIR/velodyne/$MAP_SESSION}" --output "${TARGETS_OUT:-lidar/depth_targets/stretch_$STRETCH}"
echo "PIPELINE COMPLETE"
