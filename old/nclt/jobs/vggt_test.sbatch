#!/bin/bash
# T3b step 1: compares VGGT's camera poses with NCLT's on ~50 photos of one stretch.
# Run:  STRETCH=A sbatch nclt/jobs/vggt_test.sbatch
#SBATCH --job-name=t3b-vggt-test
#SBATCH --account=rob498_rob598s002f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate.sh
source nclt/config.sh

python -u nclt/vggt_test.py --dataset "$STRETCH_DIR/dataset/$MAP_SESSION" --output "results/vggt_test/stretch_$STRETCH"
