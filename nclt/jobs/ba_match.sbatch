#!/bin/bash
# Bundle adjustment stage 1: SuperPoint + LightGlue matches between nearby photos of one stretch.
# Run all stages with:  bash nclt/run_ba.sh A
#SBATCH --job-name=ba-match
#SBATCH --account=rob498_rob598s002f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate.sh
source nclt/config.sh
python -u nclt/ba_match.py --dataset "$STRETCH_DIR/dataset/$MAP_SESSION" --output "${BA_WORK:-results/ba/stretch_$STRETCH}" $BA_FLAGS
