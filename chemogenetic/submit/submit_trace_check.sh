#!/bin/bash
TIME="${ZWBA_TIME:-2:00:00}"   # walltime; override per call: ZWBA_TIME=48:00:00 bash ...
# submit_trace_check.sh
# Usage (from repo root):
#     bash chemogenetic/submit/submit_trace_check.sh --config config_hcrt_trpv1_csn_120min
#     ... --region NAME    MapZebrain mask (default rhombencephalon_(hindbrain))
#     ... --fish TEXT      only fish whose expt_ID contains TEXT (repeatable)
#     ... --plot-only      redraw from the saved npz
CONFIG=""
EXTRA=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --config) CONFIG="$2"; shift 2 ;;
        --plot-only) EXTRA="$EXTRA $1"; shift ;;
        --region) EXTRA="$EXTRA --region $2"; shift 2 ;;
        --fish) EXTRA="$EXTRA --fish $2"; shift 2 ;;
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

LOG_DIR="logs/trace_check"
mkdir -p "$LOG_DIR"

echo "Submitting trace check of overlap cells for config: $CONFIG"

sbatch \
    --job-name="trch_${CONFIG}" \
    --cpus-per-task=4 \
    --mem=64G \
    --output="${LOG_DIR}/${CONFIG}.log" \
    --time="$TIME" \
    --wrap="$PYTHON chemogenetic/run/run_trace_check.py --config $CONFIG$EXTRA" || { echo "ERROR: sbatch failed (message above). Nothing was submitted."; exit 1; }

echo "Submitted."
echo "Log: ${LOG_DIR}/${CONFIG}.log"
