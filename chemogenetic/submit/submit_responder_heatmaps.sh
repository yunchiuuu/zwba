#!/bin/bash
TIME="${ZWBA_TIME:-2:00:00}"   # walltime; override per call: ZWBA_TIME=48:00:00 bash ...
# submit_responder_heatmaps.sh
# ============================
# Per-fish heat maps (+ mean ± SD) of the responder cells of chosen regions and z planes; ONE PDF PER REGION.
# Needs the responder index files of the chosen type (stage G / F1 / F2) and medoids_template_vox.npy.
#
# Usage (from repo root):
#     bash chemogenetic/submit/submit_responder_heatmaps.sh --config config_hcrt_trpv1_csn_120min --phasic-pos \
#          --z-bins 7,8,9 --regions medulla_oblongata,telencephalon
#     responder type (one of): --phasic-pos --phasic-neg --tonic-dz-pos --tonic-dz-neg --tonic-glm-pos --tonic-glm-neg
#     ... --z-bins 7,8,9 | 6-9 | all      coarse-z bins as in the z-plane PDFs (bin k = template planes 2k, 2k+1)
#     ... --regions A,B,C                  MapZebrain mask names (exact or a unique part); 'wholebrain' = no region filter
#     ... --list-regions                   print the region names that exist (runs here, no job)
#     ... --sort effect|ap|z  --max-rows N  --bin SEC  --smooth SEC  --vmax X  --min-cells N  --plot-only
# Values are quoted when passed on, so region names with parentheses, e.g. 'rhombencephalon_(hindbrain)', work.

CONFIG=""
EXTRA=""
LIST=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --config) CONFIG="$2"; shift 2 ;;
        --phasic-pos|--phasic-neg|--tonic-dz-pos|--tonic-dz-neg|--tonic-glm-pos|--tonic-glm-neg|--plot-only) EXTRA="$EXTRA $1"; shift ;;
        --list-regions) LIST=1; EXTRA="$EXTRA $1"; shift ;;
        --z-bins|--regions|--sort|--max-rows|--bin|--smooth|--vmax|--min-cells) EXTRA="$EXTRA $1 '$2'"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

if [ -z "$CONFIG" ]; then
    echo "ERROR: --config is required."; exit 1
fi

PYTHON=$(python3 -c "
import sys
sys.path.insert(0, 'chemogenetic/config')
from ${CONFIG} import PYTHON_BIN
print(PYTHON_BIN)
") || { echo "ERROR: could not read PYTHON_BIN from chemogenetic/config/${CONFIG}.py (run from the repo root; check the config name)"; exit 1; }
[ -x "$PYTHON" ] || { echo "ERROR: PYTHON_BIN does not exist or is not executable: $PYTHON  (set PYTHON_BIN in your config)"; exit 1; }

if [ "$LIST" = "1" ]; then
    eval "$PYTHON -u chemogenetic/run/run_responder_heatmaps.py --config $CONFIG $EXTRA"
    exit $?
fi

LOG_DIR="logs/responder_heatmaps"
mkdir -p "$LOG_DIR"

echo "Submitting responder heat maps for config: $CONFIG"

sbatch \
    --job-name="rhm_${CONFIG}" \
    --cpus-per-task=4 \
    --mem=32G \
    --output="${LOG_DIR}/${CONFIG}.log" \
    --time="$TIME" \
    --wrap="$PYTHON -u chemogenetic/run/run_responder_heatmaps.py --config $CONFIG$EXTRA" || { echo "ERROR: sbatch failed (message above). Nothing was submitted."; exit 1; }

echo "Submitted."
echo "Monitor: squeue -u \$USER"
echo "Log:     ${LOG_DIR}/${CONFIG}.log"
