#!/usr/bin/env bash
# Alibaba-Qwen-Audio-3.1-ASR-Flash-api（方言ASR能力）：识别 + CER 一键运行，分 stage 执行。
#   stage 0：解码  stage 1：计算 CER
# 用法: bash run.sh [--stage N] [--stop_stage M] <wav.list|wav.scp|单个wav> <ref.txt> <输出目录>
#   默认从 stage 0 跑到 stage 1。例：bash run.sh --stage 1 wav.scp ref.txt ./results 只重算 CER
# 接口密钥在 config.json（可用 CONFIG=其他配置文件 覆盖）
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
CONFIG="${CONFIG:-config.json}"
stage=0
stop_stage=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage)                    stage="$2";      shift 2 ;;
        --stop_stage|--stop-stage)  stop_stage="$2"; shift 2 ;;
        *) break ;;
    esac
done
if [ "$stage" -le 1 ] && [ "$stop_stage" -ge 0 ] && [ $# -lt 3 ]; then
    echo "缺少参数：bash run.sh [--stage N] [--stop_stage M] <wav.list|wav.scp|单个wav> <ref.txt> <输出目录>" >&2
    exit 1
fi
INPUT="${1:-}"
REF="${2:-}"
OUT_DIR="${3:-.}"
HYP="$OUT_DIR/hyp.txt"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}localhost,127.0.0.1,.aliyuncs.com"
export PYTHONIOENCODING=utf-8
mkdir -p "$OUT_DIR"

if [ "$stage" -le 0 ] && [ "$stop_stage" -ge 0 ]; then
    echo "[stage 0] 解码 -> $HYP"
    "$PYTHON" aliyun_qwen_asr.py --config "$CONFIG" --model qwen-audio-3.1-asr-flash --language-hint "" --input "$INPUT" --output-dir "$OUT_DIR/work" --output "$HYP" --format text
fi

if [ "$stage" -le 1 ] && [ "$stop_stage" -ge 1 ]; then
    echo "[stage 1] 计算 CER -> $OUT_DIR/cer"
    "$PYTHON" ../computer_wer.py --ref-text "$REF" --hyp-text "$HYP" --exp-dir "$OUT_DIR/cer" || exit 1
fi
