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

# LightGlue (the final setup's matcher) is missing from some copies of the shared environment, which teammates
# can't write to. Install it into node-local /tmp for this job only (same pinned commit as setup.sh).
if ! python -c "import lightglue" 2>/dev/null; then
    PYLIB="/tmp/${SLURM_JOB_ID:-$$}_pylib"
    pip install -q --no-deps --target "$PYLIB" \
        "https://github.com/cvg/LightGlue/archive/5a650c444718caffc2669dc0094cde908f42dd73.zip"
    export PYTHONPATH="$PYLIB${PYTHONPATH:+:$PYTHONPATH}"
    # LightGlue imports kornia at start-up; add it too if the environment lacks it.
    python -c "import kornia" 2>/dev/null || pip install -q --no-deps --target "$PYLIB" kornia kornia_rs
    python -c "import lightglue; print('LightGlue installed for this job in', '$PYLIB')"
fi

for stretch in ${DEPTH_STRETCHES:-A_bapc A}; do
    export STRETCH=$stretch
    source nclt/config.sh
    echo "=== stretch $stretch: $(latest_checkpoint)"
    python -u nclt/analysis/depth_check.py --checkpoint "$(latest_checkpoint)" --backend "$NB_BACKEND" \
        --output "results/depth_check/stretch_$stretch${SPLAT_TAG:+_$SPLAT_TAG}"${MAX_PHOTOS:+--max_photos $MAX_PHOTOS} ${LIDAR_DIR:+--lidar_dir $LIDAR_DIR}
done
echo "PIPELINE COMPLETE"
