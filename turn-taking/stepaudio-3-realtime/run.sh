#!/usr/bin/env bash
# StepAudio-3-Realtime turn-taking inference/evaluation.
#
# Usage:
#   ./run.sh infer --dataset ez_zh --task complete
#   ./run.sh infer --dataset ez_zh --task complete --limit 2
#   ./run.sh eval
#   ./run.sh semantic --llm-mode all
#
# Default output: results/stepaudio3/.
# Semantic output: results/eval_turn_semantic/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="$ROOT/common:${PYTHONPATH:-}"

CONFIG="$ROOT/config/stepaudio.yaml"

usage() {
  cat <<'EOF'
Usage:
  ./run.sh infer    --dataset DATASET --task TASK [infer options]
  ./run.sh eval     [eval options]
  ./run.sh semantic [semantic eval options]

Examples:
  ./run.sh infer --dataset ez_zh --task complete --limit 2
  ./run.sh eval --infer-root results/stepaudio3
  ./run.sh semantic --llm-mode all
EOF
}

cmd="${1:-}"
if [ -z "$cmd" ]; then usage; exit 1; fi
shift

case "$cmd" in
  infer)
    exec "$PYTHON_BIN" "$ROOT/scripts/infer_stepaudio3_realtime.py" \
      --config "$CONFIG" \
      --model-key stepaudio3 \
      "$@"
    ;;
  eval)
    exec "$PYTHON_BIN" "$ROOT/common/eval_turn_metrics.py" \
      --config "$CONFIG" \
      --model-key stepaudio3 \
      --out-root "$ROOT/results/eval_turn" \
      "$@"
    ;;
  semantic)
    exec "$PYTHON_BIN" "$ROOT/common/eval_turn_metrics_semantic.py" \
      --config "$CONFIG" \
      --model-key stepaudio3 \
      --out-root "$ROOT/results/eval_turn_semantic" \
      "$@"
    ;;
  -h|--help)
    usage
    ;;
  *)
    usage
    exit 1
    ;;
esac
