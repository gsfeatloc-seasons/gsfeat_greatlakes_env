# Sourced by GPU jobs that use the final setup's matcher (SuperPoint + LightGlue), after activate.sh.
# LightGlue is missing from some copies of the shared environment, which teammates can't write to. This installs it
# into node-local /tmp for this job only (same pinned commit as setup.sh), plus kornia if the environment lacks it.
if ! python -c "import lightglue" 2>/dev/null; then
    PYLIB="/tmp/${SLURM_JOB_ID:-$$}_pylib"
    pip install -q --no-deps --target "$PYLIB" \
        "https://github.com/cvg/LightGlue/archive/5a650c444718caffc2669dc0094cde908f42dd73.zip"
    export PYTHONPATH="$PYLIB${PYTHONPATH:+:$PYTHONPATH}"
    python -c "import kornia" 2>/dev/null || pip install -q --no-deps --target "$PYLIB" kornia kornia_rs
    python -c "import lightglue; print('LightGlue installed for this job in', '$PYLIB')"
fi
