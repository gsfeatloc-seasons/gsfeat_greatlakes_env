#!/bin/bash
# Connects this clone to the team's shared environment, corrected photos and trained splats.
# Nothing is downloaded or installed, and the shared files are read-only.
#
# Usage (once):   bash setup_shared.sh <shared folder> [<Slurm account>]
# Later (to pick up new splats):   bash setup_shared.sh
# The shared folder and account come from the team's setup notes. Both are saved in local.env (never committed),
# which activate.sh loads, so every sbatch after `source activate.sh` uses that account.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
[ -f local.env ] && source local.env
SHARED="${1:-${GSFEAT_SHARED:-}}"
ACCOUNT="${2:-${SBATCH_ACCOUNT:-}}"

if [ -z "$SHARED" ]; then
    echo "Usage: bash setup_shared.sh <shared folder> [<Slurm account>]" >&2
    echo "The shared folder path is in the team's setup notes." >&2
    exit 1
fi
if [ ! -x "$SHARED/.mamba/gsfeatloc/bin/python" ]; then
    echo "Can't read the shared folder: $SHARED" >&2
    echo "Ask the person who owns it to check that it still exists and that you can read it." >&2
    exit 1
fi

{
    echo "# Written by setup_shared.sh. Machine-specific; never committed."
    echo "export GSFEAT_SHARED=\"$SHARED\""
    [ -n "$ACCOUNT" ] && echo "export SBATCH_ACCOUNT=\"$ACCOUNT\""
} > local.env

ln -sfn "$SHARED/.mamba" .mamba
ln -sfn "$SHARED/third_party" third_party
ln -sfn "$SHARED/data" data
mkdir -p logs results/splat
# Every trained splat in the shared folder (original and clean maps). Run this again to pick up new ones.
for splat in "$SHARED"/results/splat/*/; do
    target="results/splat/$(basename "$splat")"
    # Never touch a splat you trained yourself with the same name.
    if [ -e "$target" ] && [ ! -L "$target" ]; then continue; fi
    ln -sfn "${splat%/}" "$target"
done
# The owner's GSFeatLoc results and the report tables and charts, read-only. Your own runs go in results/gsfeatloc/.
ln -sfn "$SHARED/results/gsfeatloc" shared_results
ln -sfn "$SHARED/results/report" shared_report

echo "Linked splats: $(ls results/splat | tr '\n' ' ')"
echo "Shared results: shared_results/   Report tables and charts: shared_report/"
[ -n "$ACCOUNT" ] && echo "Slurm account: $ACCOUNT (saved in local.env)" || echo "No Slurm account given: jobs use your Slurm default."
echo "Done. Next:"
echo "  source activate.sh"
echo "  bash nclt/run_localize.sh"
