#!/bin/bash
# Bundle adjustment stage 2 (CPU only): refines the poses and writes the stretch_<S>_ba dataset.
#SBATCH --job-name=ba-refine
#SBATCH --account=rob498_rob598s002f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source nclt/config.sh
# The official pycolmap lives in its own environment, because gsplat needs a different package of the same name.
OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK .mamba/colmap/bin/python -u nclt/ba_refine.py \
    --dataset "$STRETCH_DIR/dataset/$MAP_SESSION" --matches "${BA_WORK:-results/ba/stretch_$STRETCH}" $BA_FLAGS \
    --output "data/nclt/stretch_${STRETCH}_${BA_SUFFIX:-ba}/dataset/$MAP_SESSION" --prior_sigma "${PRIOR_SIGMA:-0}"
