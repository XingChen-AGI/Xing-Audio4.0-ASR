#!/usr/bin/env bash
# Qwen-Audio-3.1-Realtime-Plus turn-taking inference/evaluation.
#
# Usage:
#   ./run.sh infer --mode smart_turn_v2 --dataset ez_zh --task complete
#   ./run.sh infer --mode smart_turn    --dataset ez_zh --task complete --limit 2
#   ./run.sh eval  --mode smart_turn_v2
#   ./run.sh semantic --mode smart_turn_v2 --llm-mode all
#   ./run.sh eval  --mode smart_turn_v2 --infer-root results/qwen_audio_realtime_v2
#
# Default output:
#   results/qwen_audio_realtime/      (smart_turn)
#   results/qwen_audio_realtime_v2/   (smart_turn_v2)
#   results/eval_turn_semantic/<mode>/ (semantic)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="$ROOT/common:${PYTHONPATH:-}"

usage() {
  cat <<'EOF'
Usage:
  ./run.sh infer    --mode smart_turn|smart_turn_v2 --dataset DATASET --task TASK [infer options]
  ./run.sh eval     --mode smart_turn|smart_turn_v2 [eval options]
  ./run.sh semantic --mode smart_turn|smart_turn_v2 [semantic eval options]

Examples:
  ./run.sh infer --mode smart_turn_v2 --dataset ez_zh --task complete --limit 2
  ./run.sh eval  --mode smart_turn_v2 --infer-root results/qwen_audio_realtime_v2
  ./run.sh semantic --mode smart_turn_v2 --llm-mode all
EOF
}

cmd="${1:-}"
if [ -z "$cmd" ]; then usage; exit 1; fi
shift

mode=""
case "$cmd" in
  infer|eval|semantic)
    # Extract --mode; pass remaining arguments to Python
    args=()
    while [ "$#" -gt 0 ]; do
      case "$1" in
        --mode)
          [ "$#" -ge 2 ] || { echo "ERROR: --mode requires a value" >&2; exit 1; }
          mode="$2"; shift 2 ;;
        *)
          args+=("$1"); shift ;;
      esac
    done
    ;;
  -h|--help)
    usage; exit 0 ;;
  *)
    usage; exit 1 ;;
esac

case "$mode" in
  smart_turn)
    CONFIG="$ROOT/config/smart_turn.yaml"
    MODEL_KEY="qwen_audio_realtime"
    MODE_DIR="smart_turn"
    ;;
  smart_turn_v2)
    CONFIG="$ROOT/config/smart_turn_v2.yaml"
    MODEL_KEY="qwen_audio_realtime_v2"
    MODE_DIR="smart_turn_v2"
    ;;
  *)
    echo "ERROR: --mode must be smart_turn or smart_turn_v2" >&2
    usage
    exit 1
    ;;
esac

if [ "$cmd" = "infer" ]; then
  exec "$PYTHON_BIN" "$ROOT/scripts/infer_qwen_audio_realtime.py" \
    --config "$CONFIG" \
    --model-key "$MODEL_KEY" \
    ${args[@]+"${args[@]}"}
fi

if [ "$cmd" = "semantic" ]; then
  exec "$PYTHON_BIN" "$ROOT/common/eval_turn_metrics_semantic.py" \
    --config "$CONFIG" \
    --model-key "$MODEL_KEY" \
    --out-root "$ROOT/results/eval_turn_semantic/$MODE_DIR" \
    ${args[@]+"${args[@]}"}
fi

# eval
OUT_ROOT="$ROOT/results/eval_turn/$MODE_DIR"
exec "$PYTHON_BIN" "$ROOT/common/eval_turn_metrics.py" \
  --config "$CONFIG" \
  --model-key "$MODEL_KEY" \
  --out-root "$OUT_ROOT" \
  ${args[@]+"${args[@]}"}
