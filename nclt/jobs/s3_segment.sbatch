#!/bin/bash
# S3 scene content: segments every query photo of the stretches (buildings, vegetation, sky, road, ...).
#   sbatch nclt/jobs/s3_segment.sbatch                 (all of A B C)
#   STRETCHES="A" sbatch nclt/jobs/s3_segment.sbatch
# transformers is installed into node-local /tmp for the job, so it adds no files to the class storage
# (the class allocation is close to its file-count limit).
#SBATCH --job-name=s3-segment
#SBATCH --account=rob498_rob598s002f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate.sh
PYDEPS="${TMPDIR:-/tmp}/seg_py_$SLURM_JOB_ID"
trap 'rm -rf "$PYDEPS"' EXIT
pip install -q --no-deps --target "$PYDEPS" "transformers==4.46.3" "tokenizers==0.20.3" safetensors regex
PYTHONPATH="$PYDEPS" python -u nclt/segment_queries.py --stretches ${STRETCHES:-A B C}
