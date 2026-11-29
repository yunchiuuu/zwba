#!/bin/bash
TIME="${ZWBA_TIME:-1:00:00}"   # walltime; override per call: ZWBA_TIME=48:00:00 bash ...
# submit_voxelperm_patch_phasic.sh
# Usage (from repo root):
#     bash chemogenetic/submit/submit_voxelperm_patch_phasic.sh --config config_hcrt_trpv1_csn_120min
#     ... --patch glm,neg,up     which significant patches of the voxel-difference result: glm|dz|conj , pos|neg , up|down
#     ... --result enrich_sm2-2-1  tag of the voxel-difference file (use frac_sm2-2-1 for the --stat frac run)
#     ... --mark TEXT              mark fish whose expt_ID contains TEXT (repeatable); nothing is excluded
#     ... --plot-only
CONFIG=""
EXTRA=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --config) CONFIG="$2"; shift 2 ;;
        --plot-only) EXTRA="$EXTRA $1"; shift ;;
        --patch|--result|--mark) EXTRA="$EXTRA $1 $2"; shift 2 ;;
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

LOG_DIR="logs/voxelperm_patch_phasic"
mkdir -p "$LOG_DIR"

echo "Submitting voxel-permutation patch phasic traces for config: $CONFIG"

sbatch \
    --job-name="pphas_${CONFIG}" \
    --cpus-per-task=4 \
    --mem=48G \
    --output="${LOG_DIR}/${CONFIG}.log" \
    --time="$TIME" \
    --wrap="$PYTHON chemogenetic/run/run_voxelperm_patch_phasic.py --config $CONFIG$EXTRA" || { echo "ERROR: sbatch failed (message above). Nothing was submitted."; exit 1; }

echo "Submitted."
echo "Log: ${LOG_DIR}/${CONFIG}.log"
