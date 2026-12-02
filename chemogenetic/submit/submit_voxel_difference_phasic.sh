#!/bin/bash
TIME="${ZWBA_TIME:-1:30:00}"   # walltime; override per call: ZWBA_TIME=48:00:00 bash ...
# submit_voxel_difference_phasic.sh
# Usage (from repo root):
#     bash chemogenetic/submit/submit_voxel_difference_phasic.sh --config config_hcrt_trpv1_csn_120min
#     ... --stat enrich|frac     enrichment over the fish's whole-brain rate (default) or the plain rate
#     ... --smooth 3,3,1         Gaussian sigma in coarse voxels (default 2,2,1)
#     ... --min-support N        effective cells every fish needs under the kernel (default 20)
#     ... --exclude TEXT         leave out fish whose expt_ID contains TEXT (repeatable)
#     ... --no-regions | --plot-only
CONFIG=""
EXTRA=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --config) CONFIG="$2"; shift 2 ;;
        --plot-only|--no-regions) EXTRA="$EXTRA $1"; shift ;;
        --stat|--smooth|--min-support|--cft|--n-perm|--exclude) EXTRA="$EXTRA $1 $2"; shift 2 ;;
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

LOG_DIR="logs/voxel_difference_phasic"
mkdir -p "$LOG_DIR"

echo "Submitting voxelwise HCRT-TRPV1 vs CTRL phasic-responder difference for config: $CONFIG"

sbatch \
    --job-name="vdifph_${CONFIG}" \
    --cpus-per-task=4 \
    --mem=32G \
    --output="${LOG_DIR}/${CONFIG}.log" \
    --time="$TIME" \
    --wrap="$PYTHON chemogenetic/run/run_voxel_difference_phasic.py --config $CONFIG$EXTRA" || { echo "ERROR: sbatch failed (message above). Nothing was submitted."; exit 1; }

echo "Submitted."
echo "Log: ${LOG_DIR}/${CONFIG}.log"
