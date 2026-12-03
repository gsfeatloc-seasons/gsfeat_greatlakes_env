# Settings shared by every NCLT step. The first session is used to train the splat.
SESSIONS="2012-08-04 2012-11-04 2012-02-12"
MAP_SESSION="${SESSIONS%% *}"
NCLT_URL="https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu"
# Route stretch, from nclt/stretch_<letter>.json. Pick another per run:  STRETCH=B bash nclt/run_localize.sh
STRETCH="${STRETCH:-A}"
export STRETCH_DIR="data/nclt/stretch_$STRETCH"

# Splat method (the project uses gsplat; the hook for other methods was never used, see old/README.md).
METHOD="${METHOD:-gsplat}"
if [ "$METHOD" = gsplat ]; then
    # SPLAT_TAG names a variant trained on the same data, e.g. SPLAT_TAG=depth -> stretch_A_bapc_2012-08-04_depth.
    NAME="stretch_${STRETCH}_$MAP_SESSION${SPLAT_TAG:+_$SPLAT_TAG}"
    # gsplat lives in the main environment. Other methods would run in their own (old/nclt/jobs/install_method.sbatch).
    NB_BACKEND=python
else
    NAME="stretch_${STRETCH}_${MAP_SESSION}_$METHOD"
    NB_BACKEND=conda
    # NerfBaselines needs the conda command to start that environment. It goes last on PATH so it can't
    # replace this environment's python.
    case ":$PATH:" in *:/sw/pkgs/arc/mamba/py3.12/condabin:*) ;; *) export PATH="$PATH:/sw/pkgs/arc/mamba/py3.12/condabin" ;; esac
fi
SPLAT_DIR="results/splat/$NAME"
RESULTS_DIR="results/gsfeatloc/$NAME"

# The newest checkpoint folder in SPLAT_DIR, or nothing if training hasn't finished.
latest_checkpoint() {
    ls -d "$SPLAT_DIR"/checkpoint-* 2>/dev/null | sort -V | tail -1
}
