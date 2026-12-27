#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
log_dir="${VLE_LOG_DIR:-/logs/verifier}"
python="${VLE_PYTHON:-python3}"
mkdir -p "$log_dir"
"$python" -I -B "$here/evaluate.py" \
  --gt "$here/gt.json" --pred "$workspace/answer.json" \
  --reward "$log_dir/reward.txt" --report "$log_dir/report.json"
cat "$log_dir/report.json"
