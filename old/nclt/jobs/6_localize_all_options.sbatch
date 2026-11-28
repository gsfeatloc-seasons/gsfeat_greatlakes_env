#!/bin/bash
# Extra rounds per photo:  ROUNDS=3 sbatch nclt/jobs/6_localize.sbatch
# Appearance code:         APPEARANCE=fit sbatch nclt/jobs/6_localize.sbatch   (zero | mean | fit; results get _app-<mode>)
# Only some start levels: LOC_LEVELS="3 4" sbatch nclt/jobs/6_localize.sbatch   (index into LEVELS in localize.py)
# Season-aware matching:  SEASON_MASK=1 sbatch ...   (results get _smask; needs results/segmentation/masks, PLAN.md W5)
# Quick test:             MAX_PHOTOS=20 TEST_OUT=results/test_x LOC_LEVELS=1 ONLY_SESSIONS=2012-02-12 sbatch ...
# Another matcher:         MATCHER=superpoint-lg sbatch nclt/jobs/6_localize.sbatch   (results get a _<matcher> suffix)
# Prepares test photos for each session, runs GSFeatLoc on the splat, and prints the results.
#SBATCH --job-name=nclt-6-localize
#SBATCH --account=rob498_rob598s002f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate.sh
source nclt/config.sh
MATCHER="${MATCHER:-spsg}"
[ "$MATCHER" = spsg ] || RESULTS_DIR="${RESULTS_DIR}_$MATCHER"
APPEARANCE="${APPEARANCE:-zero}"
[ "$APPEARANCE" = zero ] || RESULTS_DIR="${RESULTS_DIR}_app-$APPEARANCE"
[ -n "$SEASON_MASK" ] && RESULTS_DIR="${RESULTS_DIR}_smask"
[ -n "$TEST_OUT" ] && RESULTS_DIR="$TEST_OUT"
SESSIONS="${ONLY_SESSIONS:-$SESSIONS}"
# Extra packages go to node-local /tmp, not the class storage (it is near its file-count limit).
PIP_EXTRA=""
[ "$MATCHER" = roma ] && PIP_EXTRA="romatch==0.1.2"
if [ -n "$PIP_EXTRA" ]; then
    PYDEPS="${TMPDIR:-/tmp}/loc_py_$SLURM_JOB_ID"
    trap 'rm -rf "$PYDEPS"' EXIT
    pip install -q --no-deps --target "$PYDEPS" $PIP_EXTRA
    export PYTHONPATH="$PYDEPS${PYTHONPATH:+:$PYTHONPATH}"
fi
unset DISPLAY WAYLAND_DISPLAY
export MPLBACKEND=Agg

for session in $SESSIONS; do
    if [ ! -f "$STRETCH_DIR/queries/$session/poses.json" ]; then
        python -u nclt/build_dataset.py --stage queries --session "$session"
    fi
done

python -u old/nclt/localize_all_options.py --checkpoint "$(latest_checkpoint)" --backend "$NB_BACKEND" --sessions $SESSIONS --output "$RESULTS_DIR" --rounds "${ROUNDS:-1}" --matcher "$MATCHER" --appearance "$APPEARANCE" ${LOC_LEVELS:+--levels $LOC_LEVELS} ${SEASON_MASK:+--season_mask results/segmentation/masks} ${MAX_PHOTOS:+--max_photos $MAX_PHOTOS}
if [ "${ROUNDS:-1}" = 1 ]; then
    python nclt/show_results.py "$RESULTS_DIR"
else
    for k in $(seq 1 "$ROUNDS"); do python nclt/show_results.py "${RESULTS_DIR}_r$k"; done
fi
echo "PIPELINE COMPLETE"
