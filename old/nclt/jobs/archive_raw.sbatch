#!/bin/bash
# Moves the raw NCLT .tiff photos (data/nclt/stretch_<S>/images, only needed to rebuild a dataset) to the rob535
# allocation and leaves a link in their place, so every script still works. Frees ~81k files on the rob498 class
# allocation, which is near its file-count limit.   sbatch nclt/jobs/archive_raw.sbatch
# To move them back: rm data/nclt/stretch_<S>/images && rsync -a "$DEST/stretch_<S>/images/" data/nclt/stretch_<S>/images/
#SBATCH --job-name=archive-raw
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
DEST=/scratch/rob535_navarch565_f26_class_root/rob535_navarch565_f26_class/nandann/gsfeat_archive/nclt_raw
listing() { (cd "$1" && find . -type f -printf '%P %s\n' | sort); }
for S in ${STRETCHES:-A B C}; do
    src="data/nclt/stretch_$S/images"
    if [ -L "$src" ]; then echo "stretch $S: already a link, skipping"; continue; fi
    mkdir -p "$DEST/stretch_$S"
    echo "stretch $S: copying $(find "$src" -type f | wc -l) files"
    rsync -a "$src/" "$DEST/stretch_$S/images/"
    if ! diff -q <(listing "$src") <(listing "$DEST/stretch_$S/images") >/dev/null; then
        echo "stretch $S: COPY CHECK FAILED, original left in place"; exit 1
    fi
    mv "$src" "$src.moving"
    ln -s "$DEST/stretch_$S/images" "$src"
    rm -rf "$src.moving"
    echo "stretch $S: moved and linked"
done
echo "ARCHIVE COMPLETE"
