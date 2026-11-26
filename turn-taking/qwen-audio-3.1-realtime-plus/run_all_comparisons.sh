#!/usr/bin/env bash
# Run all turn-taking comparisons in one shot.
#
# Comparisons:
#   1. Qwen smart_turn:      results/qwen_audio_realtime
#   2. Qwen smart_turn_v2:   results/qwen_audio_realtime_v2
#   3. StepAudio server_vad: ../stepaudio-3-realtime/results/stepaudio3
#
# Methods:
#   - strict:   common/eval_turn_metrics.py
#   - semantic: common/eval_turn_metrics_semantic.py --llm-mode all
#               with optional ground-truth alignment for GT_ALIGN_DATASETS
#
# Usage:
#   bash run_all_comparisons.sh
#
# The stepaudio-3-realtime directory exposes the same script through a symlink:
#   cd stepaudio-3-realtime && bash run_all_comparisons.sh
#
# Optional environment variables:
#   PYTHON_BIN=python
#   OUT_ROOT=results/eval_compare
#   LOG_DIR=logs/compare
#   LLM_WORKERS=8
#   ASR_GPU_ID=0
#   T_WAIT_S=-1
#   RUN_STRICT=1
#   RUN_SEMANTIC=1
#   RUN_GT_ALIGN=1        # run common/align_gt_text.py first
#   GT_ALIGN_DATASETS=ez_zh,ez_en
#   GT_ALIGN_OVERWRITE=0
#   ASR_PYTHON_BIN=/path/to/qwen3asr/bin/python
#   RUN_ASR_INPUT=0       # optional ASR fallback for user end
#   DRY_RUN=0
set -u

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
ROOT="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "$ROOT/.." && pwd)"
cd "$ROOT"

QWEN_DIR="$ROOT"
STEP_DIR="$REPO_ROOT/stepaudio-3-realtime"
COMMON="$QWEN_DIR/common"
QWEN_INFER="$QWEN_DIR/results/qwen_audio_realtime"
QWEN_V2_INFER="$QWEN_DIR/results/qwen_audio_realtime_v2"
STEP_INFER="$STEP_DIR/results/stepaudio3"

PYTHON_BIN="${PYTHON_BIN:-python}"
OUT_ROOT="${OUT_ROOT:-results/eval_compare}"
LOG_DIR="${LOG_DIR:-logs/compare}"
LLM_WORKERS="${LLM_WORKERS:-8}"
ASR_GPU_ID="${ASR_GPU_ID:-0}"
T_WAIT_S="${T_WAIT_S:--1}"
USER_END_MAX_ASR_VAD_DELTA="${USER_END_MAX_ASR_VAD_DELTA:-1.0}"
RUN_STRICT="${RUN_STRICT:-1}"
RUN_SEMANTIC="${RUN_SEMANTIC:-1}"
RUN_GT_ALIGN="${RUN_GT_ALIGN:-1}"
GT_ALIGN_DATASETS="${GT_ALIGN_DATASETS:-ez_zh,ez_en}"
GT_ALIGN_OVERWRITE="${GT_ALIGN_OVERWRITE:-0}"
ASR_PYTHON_BIN="${ASR_PYTHON_BIN:-}"
RUN_ASR_INPUT="${RUN_ASR_INPUT:-0}"
DRY_RUN="${DRY_RUN:-0}"

mkdir -p "$LOG_DIR"

echo "============================================================"
echo "Turn-taking comparison"
echo "  root        : $ROOT"
echo "  out_root    : $OUT_ROOT"
echo "  log_dir     : $LOG_DIR"
echo "  python      : $PYTHON_BIN"
echo "  llm_workers : $LLM_WORKERS"
echo "  asr_gpu_id  : $ASR_GPU_ID"
echo "  t_wait_s    : $T_WAIT_S"
echo "  asr_vad_max : $USER_END_MAX_ASR_VAD_DELTA"
echo "  strict      : $RUN_STRICT"
echo "  semantic    : $RUN_SEMANTIC"
echo "  gt_align    : $RUN_GT_ALIGN  ($GT_ALIGN_DATASETS)"
echo "  asr_input   : $RUN_ASR_INPUT"
echo "  dry_run     : $DRY_RUN"
echo "============================================================"

FAILED=0

run_cmd() {
  local log="$1"
  shift
  if [ "$DRY_RUN" = "1" ]; then
    printf '[dry-run]'
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  echo ""
  echo "------------------------------------------------------------"
  echo "RUN: $*"
  echo "LOG: $log"
  echo "------------------------------------------------------------"
  "$@" 2>&1 | tee "$log"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "WARN: command failed with exit code $rc: $*" >&2
    FAILED=$((FAILED + 1))
  fi
  return 0
}

resolve_asr_python() {
  local config="$1"
  local py="${ASR_PYTHON_BIN:-}"
  if [ -z "$py" ]; then
    py="$("$PYTHON_BIN" - "$config" <<'PY'
import sys
import yaml
cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
print((cfg.get("asr") or {}).get("python_exe") or "")
PY
)"
  fi
  printf '%s' "$py"
}

run_gt_align() {
  local label="$1"
  local infer_root="$2"
  local config="$3"
  local model_key="$4"
  if [ "$RUN_GT_ALIGN" != "1" ] || [ -z "$GT_ALIGN_DATASETS" ]; then
    return 0
  fi
  local asr_python
  asr_python="$(resolve_asr_python "$config")"
  if [ -z "$asr_python" ] || [ ! -x "$asr_python" ]; then
    echo "WARN: ASR python not found/executable ($asr_python); skipping GT align" >&2
    return 0
  fi
  local log="$LOG_DIR/${label}_gt_align.log"
  local extra=()
  if [ "$GT_ALIGN_OVERWRITE" = "1" ]; then
    extra=(--overwrite)
  fi
  run_cmd "$log" "$asr_python" "$COMMON/align_gt_text.py" \
    --config "$config" \
    --infer-root "$infer_root" \
    --model-key "$model_key" \
    --dataset "$GT_ALIGN_DATASETS" \
    --gpu-id "$ASR_GPU_ID" \
    ${extra[@]+"${extra[@]}"}
}

run_strict() {
  local label="$1"
  local infer_root="$2"
  local config="$3"
  local model_key="$4"
  local out="$OUT_ROOT/$label/strict"
  local log="$LOG_DIR/${label}_strict.log"
  run_cmd "$log" "$PYTHON_BIN" "$COMMON/eval_turn_metrics.py" \
    --config "$config" \
    --model-key "$model_key" \
    --infer-root "$infer_root" \
    --out-root "$out"
}

run_semantic() {
  local label="$1"
  local infer_root="$2"
  local config="$3"
  local model_key="$4"
  local out="$OUT_ROOT/$label/semantic"
  local log="$LOG_DIR/${label}_semantic.log"
  local asr_args=()
  if [ "$RUN_ASR_INPUT" = "1" ]; then
    asr_args=(--run-asr-input)
  fi
  run_cmd "$log" "$PYTHON_BIN" "$COMMON/eval_turn_metrics_semantic.py" \
    --config "$config" \
    --model-key "$model_key" \
    --infer-root "$infer_root" \
    --out-root "$out" \
    ${asr_args[@]+"${asr_args[@]}"} \
    --llm-mode all \
    --llm-workers "$LLM_WORKERS" \
    --asr-gpu-id "$ASR_GPU_ID" \
    --t-wait-s "$T_WAIT_S" \
    --user-end-max-asr-vad-delta "$USER_END_MAX_ASR_VAD_DELTA"
}

run_one() {
  local label="$1"
  local infer_root="$2"
  local config="$3"
  local model_key="$4"
  echo ""
  echo "============================================================"
  echo "$label"
  echo "  infer_root : $infer_root"
  echo "  config     : $config"
  echo "  model_key  : $model_key"
  echo "============================================================"

  if [ "$RUN_STRICT" = "1" ]; then
    run_strict "$label" "$infer_root" "$config" "$model_key"
  fi
  if [ "$RUN_SEMANTIC" = "1" ]; then
    run_gt_align "$label" "$infer_root" "$config" "$model_key"
    run_semantic "$label" "$infer_root" "$config" "$model_key"
  fi
}

run_one "smart_turn" \
  "$QWEN_INFER" \
  "$QWEN_DIR/config/smart_turn.yaml" \
  "qwen_audio_realtime"

run_one "smart_turn_v2" \
  "$QWEN_V2_INFER" \
  "$QWEN_DIR/config/smart_turn_v2.yaml" \
  "qwen_audio_realtime_v2"

run_one "stepaudio" \
  "$STEP_INFER" \
  "$QWEN_DIR/config/stepaudio.yaml" \
  "stepaudio3"

# Combined summary.
if [ "$DRY_RUN" != "1" ]; then
  echo ""
  echo "============================================================"
  echo "Building combined comparison summary"
  echo "============================================================"
  "$PYTHON_BIN" - "$OUT_ROOT" <<'PY'
import glob
import json
import os
import sys

out_root = sys.argv[1]
rows = []

for summary_path in sorted(glob.glob(os.path.join(out_root, "*", "*", "*", "*", "summary.json"))):
    parts = summary_path.split(os.sep)
    # .../<label>/<method>/<model>/<dataset>/summary.json
    try:
        label, method, model, dataset = parts[-5:-1]
    except ValueError:
        continue
    try:
        with open(summary_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        continue

    kind = payload.get("type")
    row = {
        "label": label,
        "method": method,
        "model": model,
        "dataset": dataset,
        "type": kind,
        "n": payload.get("n"),
        "t_wait_s": (payload.get("t_wait") or {}).get("t_wait_s"),
    }
    if kind == "easy_turn":
        metrics = payload.get("metrics") or {}
        row.update({
            "ACCcomp": metrics.get("ACCcomp"),
            "ACCincomp": metrics.get("ACCincomp"),
            "ACCbc": metrics.get("ACCbc"),
            "ACCwait": metrics.get("ACCwait"),
            "ACCincomp_weighted": metrics.get("ACCincomp_weighted"),
        })
    elif kind == "inhouse":
        row.update({
            "ACC": payload.get("ACC"),
            "ACC_any": payload.get("ACC_any"),
            "ACC_weighted": payload.get("ACC_weighted"),
        })
    rows.append(row)

rows.sort(key=lambda r: (r["label"], r["method"], r["dataset"]))

md_path = os.path.join(out_root, "comparison.md")
json_path = os.path.join(out_root, "comparison.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)
    f.flush()
    os.fsync(f.fileno())

def pct(v):
    return "-" if v is None else f"{v * 100:.2f}"

lines = []
lines.append("# Turn-Taking Comparison\n")
lines.append("| comparison | method | dataset | ACCcomp | ACCincomp | ACCbc | ACCwait | ACCinc_w | ACC | ACC_any | ACC_w | t_wait |")
lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for r in rows:
    lines.append(
        f"| {r['label']} | {r['method']} | {r['dataset']} | "
        f"{pct(r.get('ACCcomp'))} | {pct(r.get('ACCincomp'))} | "
        f"{pct(r.get('ACCbc'))} | {pct(r.get('ACCwait'))} | "
        f"{pct(r.get('ACCincomp_weighted'))} | "
        f"{pct(r.get('ACC'))} | {pct(r.get('ACC_any'))} | {pct(r.get('ACC_weighted'))} | "
        f"{r.get('t_wait_s') if r.get('t_wait_s') is not None else ''} |"
    )
with open(md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
    f.flush()
    os.fsync(f.fileno())

print("\n".join(lines))
print(f"\n[compare] {json_path}")
print(f"[compare] {md_path}")
PY
fi

echo ""
echo "============================================================"
echo "DONE (failed commands: $FAILED)"
echo "  output: $OUT_ROOT"
echo "  logs  : $LOG_DIR"
echo "============================================================"
if [ "$FAILED" -ne 0 ]; then
  exit 1
fi
