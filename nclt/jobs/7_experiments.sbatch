#!/bin/bash
# Follow-up experiments on the clean map (nclt/localize/experiments.py): realistic starting guesses, the
# nearest-map-photo baseline, and solving the 5 cameras together. One job per stretch:
#   for S in A B C; do STRETCH=${S}_bapc sbatch nclt/jobs/7_experiments.sbatch; done
#   -> results/gsfeatloc/stretch_<S>_bapc_2012-08-04_superpoint-lg_x_<perturb>-<reference>-<cameras>_r{1,2}
# Then:  python nclt/analysis/compare_experiments.py
# Quick test first (about 5 minutes):  STRETCH=A_bapc MAX_PHOTOS=50 TEST_OUT=results/test_x sbatch nclt/jobs/7_experiments.sbatch
# Other levels: X_LEVELS="1 2" (index into LEVELS: 0 = 1 m, 1 = 3 m (default), 2 = 10 m, 3 = 2 m, 4 = 5 m)
# The paper's own setup (original map, SuperPoint+SuperGlue, 1 round) with and without the 5-camera solve:
#   for S in A B C; do STRETCH=$S MATCHER=spsg ROUNDS=1 X_CONFIGS="legacy:render:single sphere:render:single sphere:render:rig" sbatch nclt/jobs/7_experiments.sbatch; done
#SBATCH --job-name=nclt-7-experiments
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate.sh
source nclt/config.sh
unset DISPLAY WAYLAND_DISPLAY
export MPLBACKEND=Agg

# LightGlue (the final setup's matcher) is missing from some copies of the shared environment, which teammates
# can't write to. Install it into node-local /tmp for this job only (same pinned commit as setup.sh).
if ! python -c "import lightglue" 2>/dev/null; then
    PYLIB="/tmp/${SLURM_JOB_ID:-$$}_pylib"
    pip install -q --no-deps --target "$PYLIB" \
        "https://github.com/cvg/LightGlue/archive/5a650c444718caffc2669dc0094cde908f42dd73.zip"
    export PYTHONPATH="$PYLIB${PYTHONPATH:+:$PYTHONPATH}"
    python -c "import lightglue; print('LightGlue installed for this job in', '$PYLIB')"
fi

MATCHER="${MATCHER:-superpoint-lg}"
ROUNDS="${ROUNDS:-2}"
PREFIX="${RESULTS_DIR}_${MATCHER}_x"
[ -n "$TEST_OUT" ] && PREFIX="$TEST_OUT/stretch_${STRETCH}_${MAP_SESSION}_${MATCHER}_x"
# perturb:reference:cameras. The first reproduces the final setup (a regression check: it should match
# stretch_<S>_bapc_2012-08-04_superpoint-lg_r2 within noise). Each later line changes one thing.
CONFIGS="${X_CONFIGS:-legacy:render:single sphere:render:single sphere:render:rig planar:render:single planar:render-nearest:single planar:real:single planar:render:rig planar:real:rig}"

python -u nclt/localize/experiments.py --checkpoint "$(latest_checkpoint)" --backend "$NB_BACKEND" \
    --map_dataset "$STRETCH_DIR/dataset/$MAP_SESSION" --sessions $SESSIONS --output_prefix "$PREFIX" \
    --configs $CONFIGS --levels ${X_LEVELS:-1} --rounds "$ROUNDS" --matcher "$MATCHER" ${MAX_PHOTOS:+--max_photos $MAX_PHOTOS}
python nclt/analysis/compare_experiments.py "$(dirname "$PREFIX")" --stretch "$STRETCH" --round "$ROUNDS"
echo "PIPELINE COMPLETE"
