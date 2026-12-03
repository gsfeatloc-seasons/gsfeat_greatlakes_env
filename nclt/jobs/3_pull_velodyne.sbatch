#!/bin/bash
# Keeps only the laser scans from the stretch, for the session used to train the splat.
#SBATCH --job-name=nclt-3-velodyne
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./activate.sh
source nclt/config.sh

# PULL_STRETCHES (default: STRETCH) lists stretches to fill from one pass over the archive, e.g. "B C".
# VELODYNE_ROOT (default data/nclt) is where scans go, as <root>/stretch_<S>/velodyne/<session>. Set it when data/
# is a read-only shared copy, e.g.  STRETCH=A VELODYNE_ROOT=lidar sbatch nclt/jobs/3_pull_velodyne.sbatch
PAIRS=()
for stretch in ${PULL_STRETCHES:-$STRETCH}; do
    out="${VELODYNE_ROOT:-data/nclt}/stretch_$stretch/velodyne/$MAP_SESSION"
    if [ -f "$out/.done" ]; then
        echo "Stretch $stretch, $MAP_SESSION already done: $(cat "$out/.done")"
    else
        PAIRS+=("data/nclt/stretch_$stretch/windows_$MAP_SESSION.json" "$out")
    fi
done
if [ ${#PAIRS[@]} -eq 0 ]; then
    exit 0
fi

curl -sS --fail "$NCLT_URL/velodyne_data/${MAP_SESSION}_vel.tar.gz" | gzip -dc | \
    python -u nclt/data_prep/extract_velodyne.py "${PAIRS[@]}"
