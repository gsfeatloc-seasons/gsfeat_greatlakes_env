#!/bin/bash
# Trains the splat with METHOD (default gsplat). Skips training if this splat already exists.
# To retrain, delete the folder named by SPLAT_DIR in nclt/config.sh.
# With lidar depth loss (targets from nclt/jobs/depth_targets.sbatch), as a new splat next to the normal one:
#   STRETCH=A_bapc SPLAT_TAG=depth DEPTH_TARGETS=lidar/depth_targets/stretch_A_bapc sbatch nclt/jobs/5_train_splat.sbatch
#   -> results/splat/stretch_A_bapc_2012-08-04_depth. Loss weight: DEPTH_LAMBDA (default 0.01, gsplat's own default).
#SBATCH --job-name=nclt-5-train
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate.sh
source nclt/config.sh
unset DISPLAY WAYLAND_DISPLAY
export MPLBACKEND=Agg

if [ -n "$(latest_checkpoint)" ]; then
    echo "Splat already exists in $SPLAT_DIR. Skipping training."
    exit 0
fi

case "$METHOD" in
    gsplat) METHOD_ARGS=(--set app_opt=True --set pose_opt=True) ;;
    *) METHOD_ARGS=() ;;
esac

TRAIN=(nerfbaselines train)
if [ -n "$DEPTH_TARGETS" ]; then
    if [ "$METHOD" != gsplat ] || [ -z "$SPLAT_TAG" ]; then
        echo "DEPTH_TARGETS needs METHOD=gsplat and a SPLAT_TAG (so the normal splat is never replaced)." >&2
        exit 1
    fi
    export DEPTH_TARGETS
    TRAIN=(python -u nclt/mapping/train_with_depth.py train)
    METHOD_ARGS+=(--set depth_loss=True --set depth_lambda="${DEPTH_LAMBDA:-0.01}")
fi

"${TRAIN[@]}" --method "$METHOD" --data "$STRETCH_DIR/dataset/$MAP_SESSION" --output "$SPLAT_DIR" \
    --backend "$NB_BACKEND" --logger none --disable-output-artifact "${METHOD_ARGS[@]}"
