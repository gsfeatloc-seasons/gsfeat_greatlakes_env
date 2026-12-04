#!/bin/bash
# Prepares test photos for each session, runs GSFeatLoc on the splat, and prints the results.
# Vanilla (original map, SuperPoint+SuperGlue, 1 round):  STRETCH=A sbatch nclt/jobs/6_localize.sbatch
# Final setup (clean map, LightGlue, 2 rounds):           STRETCH=A_bapc MATCHER=superpoint-lg ROUNDS=2 sbatch nclt/jobs/6_localize.sbatch
#   -> results/gsfeatloc/stretch_A_bapc_2012-08-04_superpoint-lg_r1 (1 round) and ..._r2 (2 rounds, the final setup)
# Only some start levels:  LOC_LEVELS="1" sbatch ...   (index into LEVELS in localize.py: 0 = 1 m, 1 = 3 m, 2 = 10 m, 3 = 2 m, 4 = 5 m)
# Quick test:              MAX_PHOTOS=20 TEST_OUT=results/test_x LOC_LEVELS=1 ONLY_SESSIONS=2012-02-12 sbatch ...
#SBATCH --job-name=nclt-6-localize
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
if [ "$MATCHER" = superpoint-lg ]; then source nclt/jobs/ensure_lightglue.sh; fi
[ "$MATCHER" = spsg ] || RESULTS_DIR="${RESULTS_DIR}_$MATCHER"
[ -n "$TEST_OUT" ] && RESULTS_DIR="$TEST_OUT"
SESSIONS="${ONLY_SESSIONS:-$SESSIONS}"
unset DISPLAY WAYLAND_DISPLAY
export MPLBACKEND=Agg

for session in $SESSIONS; do
    if [ ! -f "$STRETCH_DIR/queries/$session/poses.json" ]; then
        python -u nclt/data_prep/build_dataset.py --stage queries --session "$session"
    fi
done

python -u nclt/localize/localize.py --checkpoint "$(latest_checkpoint)" --backend "$NB_BACKEND" --sessions $SESSIONS --output "$RESULTS_DIR" --rounds "${ROUNDS:-1}" --matcher "$MATCHER" ${LOC_LEVELS:+--levels $LOC_LEVELS} ${MAX_PHOTOS:+--max_photos $MAX_PHOTOS}
if [ "${ROUNDS:-1}" = 1 ]; then
    python nclt/analysis/show_results.py "$RESULTS_DIR"
else
    for k in $(seq 1 "$ROUNDS"); do python nclt/analysis/show_results.py "${RESULTS_DIR}_r$k"; done
fi
echo "PIPELINE COMPLETE"
