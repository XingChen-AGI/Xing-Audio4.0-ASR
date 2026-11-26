#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACTION="${1:-smoke}"
TEST_GROUP="${2:-all}"

TARGET_ERROR_ROOT="${TARGET_ERROR_ROOT:-${SCRIPT_DIR}/data/target-error}"
METADATA_JSONL="${METADATA_JSONL:-${TARGET_ERROR_ROOT}/injector_mass_3000.jsonl}"
PCM_ROOT="${PCM_ROOT:-${TARGET_ERROR_ROOT}/pcm16k_cache}"
RESULTS_ROOT="${RESULTS_ROOT:-${SCRIPT_DIR}/results}"
PYTHON_BIN="${PYTHON_BIN:-${SCRIPT_DIR}/.venv/bin/python}"

CONCURRENCY="${CONCURRENCY:-12}"
CONVERT_WORKERS="${CONVERT_WORKERS:-16}"
TIMEOUT="${TIMEOUT:-45}"
RETRIES="${RETRIES:-3}"
RETRY_ERRORS="${RETRY_ERRORS:-1}"
HOTWORD_WEIGHT="${HOTWORD_WEIGHT:-10}"

case "${ACTION}" in
  smoke) LIMIT=2 ;;
  all) LIMIT=0 ;;
  *)
    echo "用法: bash run_context_tests.sh [smoke|all] [all|noctx|long|types]" >&2
    exit 64
    ;;
esac

case "${TEST_GROUP}" in
  all|noctx|long|types) ;;
  *)
    echo "测试组只能是 all、noctx、long、types" >&2
    exit 64
    ;;
esac

for required in "${PYTHON_BIN}" "${SCRIPT_DIR}/.env" "${METADATA_JSONL}"; do
  [[ -e "${required}" ]] || { echo "缺少文件: ${required}" >&2; exit 1; }
done
[[ -d "${TARGET_ERROR_ROOT}/target_wav" ]] || {
  echo "缺少目录: ${TARGET_ERROR_ROOT}/target_wav" >&2
  exit 1
}
[[ -d "${TARGET_ERROR_ROOT}/wav" ]] || {
  echo "缺少目录: ${TARGET_ERROR_ROOT}/wav" >&2
  exit 1
}

mkdir -p "${PCM_ROOT}" "${RESULTS_ROOT}"

prepare_audio() {
  local source_dir="$1"
  local output_dir="$2"
  local args=(
    "${SCRIPT_DIR}/prepare_pcm_wavs.py"
    --source-dir "${source_dir}"
    --output-dir "${output_dir}"
    --workers "${CONVERT_WORKERS}"
  )
  (( LIMIT > 0 )) && args+=(--limit "${LIMIT}")
  "${PYTHON_BIN}" "${args[@]}"
}

run_variant() {
  local name="$1"
  local audio_dir="$2"
  local context_field="$3"
  local context_type="$4"
  local output_dir="${RESULTS_ROOT}/${name}"
  local args=(
    "${SCRIPT_DIR}/tencent_cloud_asr.py"
    --audio-dir "${audio_dir}"
    --metadata-jsonl "${METADATA_JSONL}"
    --reference-field target_text
    --output "${output_dir}"
    --concurrency "${CONCURRENCY}"
    --connect-timeout "${TIMEOUT}"
    --response-timeout "${TIMEOUT}"
    --retries "${RETRIES}"
  )
  if [[ -n "${context_field}" ]]; then
    args+=(--context-field "${context_field}" --context-type "${context_type}")
  fi
  [[ "${context_type}" == "hotword" ]] && args+=(--hotword-weight "${HOTWORD_WEIGHT}")
  (( LIMIT > 0 )) && args+=(--limit "${LIMIT}")
  [[ "${RETRY_ERRORS}" == "1" ]] && args+=(--retry-errors)

  echo
  echo "========================================================================"
  echo "Hy-ASR-3.0-preview | ${name}"
  echo "audio=${audio_dir}"
  echo "context_field=${context_field:-none} context_type=${context_type:-none}"
  echo "output=${output_dir} concurrency=${CONCURRENCY}"
  echo "========================================================================"

  "${PYTHON_BIN}" "${args[@]}"
  local rc=$?
  "${PYTHON_BIN}" "${SCRIPT_DIR}/evaluate_target_error.py" \
    --output-dir "${output_dir}" \
    --metadata-jsonl "${METADATA_JSONL}" || true
  return "${rc}"
}

failed=0
run_checked() {
  run_variant "$@"
  local rc=$?
  if (( rc == 0 )); then
    return 0
  fi
  if (( rc >= 2 )); then
    echo "遇到配置、账号或中断错误（exit=${rc}），停止后续场景；已有结果已保存。" >&2
    exit "${rc}"
  fi
  failed=1
  echo "该场景存在失败项；继续下一场景，同一命令可断点重试。" >&2
}

echo "[1/2] 准备 16kHz、单声道、PCM16 WAV（不会修改源文件）"
prepare_audio "${TARGET_ERROR_ROOT}/target_wav" "${PCM_ROOT}/target_wav" || exit 1
prepare_audio "${TARGET_ERROR_ROOT}/wav" "${PCM_ROOT}/wav" || exit 1

echo "[2/2] 开始上下文对照实验 action=${ACTION} group=${TEST_GROUP}"

if [[ "${TEST_GROUP}" == "all" || "${TEST_GROUP}" == "noctx" ]]; then
  run_checked target_noctx "${PCM_ROOT}/target_wav" "" "scene"
  run_checked error_noctx "${PCM_ROOT}/wav" "" "scene"
fi

if [[ "${TEST_GROUP}" == "all" || "${TEST_GROUP}" == "long" ]]; then
  run_checked target_longctx "${PCM_ROOT}/target_wav" long_context scene
  run_checked error_longctx "${PCM_ROOT}/wav" long_context scene
fi

if [[ "${TEST_GROUP}" == "all" || "${TEST_GROUP}" == "types" ]]; then
  run_checked error_domain "${PCM_ROOT}/wav" domain_tag domain
  run_checked error_dialogue "${PCM_ROOT}/wav" dialogue_history dialogue_history
  run_checked error_hotword "${PCM_ROOT}/wav" hotwords hotword
fi

echo
echo "运行结束。结果目录: ${RESULTS_ROOT}"
echo "每个场景包含 items/、uttid_text.tsv、summary.json 和 target_error_comparison*。"
exit "${failed}"
