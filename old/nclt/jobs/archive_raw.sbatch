#!/bin/bash
# Moves the raw NCLT .tiff photos (data/nclt/stretch_<S>/images, only needed to rebuild a dataset) to another
# storage allocation and leaves a link in their place, so every script still works. Frees ~81k files on an
# allocation that is near its file-count limit.   ARCHIVE_DEST=<folder> sbatch old/nclt/jobs/archive_raw.sbatch
# To move them back: rm data/nclt/stretch_<S>/images && rsync -a "$DEST/stretch_<S>/images/" data/nclt/stretch_<S>/images/
#SBATCH --job-name=archive-raw
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
DEST="${ARCHIVE_DEST:?set ARCHIVE_DEST to the folder that receives the raw photos}"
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
