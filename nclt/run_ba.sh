#!/bin/bash
# Builds the clean map: refines a stretch's NCLT camera poses with anchored bundle adjustment on map photos only,
# then trains and localizes a splat on them. The result is the new stretch <S>_bapc, scored on the same test photos as <S>.
# Run from anywhere:  bash nclt/run_ba.sh A          Another Slurm account:  ACCOUNT=<account> bash nclt/run_ba.sh B  (default: SBATCH_ACCOUNT)
# Defaults = the final method: each camera softly tied to its NCLT position (PRIOR_SIGMA=0.1 m), and only map photos
# (train_list.txt) are matched and adjusted, so test photos never touch the map. Work dir results/ba/stretch_<S>_maponly.
# Tried variants (not part of the final version, see old/README.md): PRIOR_SIGMA=0 = free BA (<S>_bac), and
# MAP_ONLY=0 = test photos included, the leaky first version (<S>_ba / <S>_bap; work dir results/ba/stretch_<S>).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs
S="$1"
ACCOUNT="${ACCOUNT:-${SBATCH_ACCOUNT:-}}"  # empty = Slurm's default account
PRIOR_SIGMA="${PRIOR_SIGMA:-0.1}"
MAP_ONLY="${MAP_ONLY:-1}"
if [ "$PRIOR_SIGMA" = 0 ]; then SUFFIX=ba; else SUFFIX=bap; fi
if [ "$MAP_ONLY" = 1 ]; then SUFFIX=${SUFFIX}c; BA_WORK="results/ba/stretch_${S}_maponly"; BA_FLAGS=--map_only
else BA_WORK="results/ba/stretch_$S"; BA_FLAGS=""; fi
export PRIOR_SIGMA BA_SUFFIX=$SUFFIX BA_WORK BA_FLAGS
src="data/nclt/stretch_$S"
dst="data/nclt/stretch_${S}_$SUFFIX"
mkdir -p "$dst"
for item in images velodyne queries; do
    [ -e "$dst/$item" ] || ln -s "$(readlink -f "$src/$item")" "$dst/$item"
done
cp "$src"/windows_*.json "$dst/"
cp "nclt/stretch_$S.json" "nclt/stretch_${S}_$SUFFIX.json"

dep() { echo "--kill-on-invalid-dep=yes --dependency=afterok:$1"; }
# Matching is skipped if it already finished for this stretch.
if [ -f "$BA_WORK/matches.npz" ]; then
    m="(reused)"
    r=$(STRETCH=$S sbatch --parsable ${ACCOUNT:+--account=$ACCOUNT} --job-name="$SUFFIX-refine-$S" nclt/jobs/ba_refine.sbatch)
else
    m=$(STRETCH=$S sbatch --parsable ${ACCOUNT:+--account=$ACCOUNT} --job-name="ba-match-$S" nclt/jobs/ba_match.sbatch)
    r=$(STRETCH=$S sbatch --parsable ${ACCOUNT:+--account=$ACCOUNT} --job-name="$SUFFIX-refine-$S" $(dep "$m") nclt/jobs/ba_refine.sbatch)
fi
t=$(STRETCH=${S}_$SUFFIX sbatch --parsable ${ACCOUNT:+--account=$ACCOUNT} --job-name="$SUFFIX-train-$S" $(dep "$r") nclt/jobs/5_train_splat.sbatch)
l=$(STRETCH=${S}_$SUFFIX sbatch --parsable ${ACCOUNT:+--account=$ACCOUNT} --job-name="$SUFFIX-localize-$S" $(dep "$t") nclt/jobs/6_localize.sbatch)
echo "Stretch $S: match $m, refine $r, train $t, localize $l"
