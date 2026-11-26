#!/usr/bin/env bash
# FiredASR2S-LLM（方言ASR能力）：识别 + CER 一键运行，分 stage 执行。
#   stage -1：下载模型（已存在则跳过）  stage 0：解码  stage 1：计算 CER
# 用法: [GPUS=0,1,2,3] bash run.sh [--stage N] [--stop_stage M] <wav.list|wav.scp|单个wav> <ref.txt> <输出目录>
#   默认从 stage -1 跑到 stage 1。例：bash run.sh --stage 1 wav.scp ref.txt ./results 只重算 CER；bash run.sh --stage -1 --stop_stage -1 只下载模型（不需要其他参数）
# 模型路径与解码参数在 config.json（可用 CONFIG=其他配置文件 覆盖）
# 多卡：stage 0 按 GPU 数切分输入，每张卡一个进程，结束后按输入顺序合并；中途失败重新执行同一条命令从断点继续。
set -uo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
CONFIG="${CONFIG:-config.json}"
GPUS="${GPUS:-0}"
stage=-1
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
export PYTHONIOENCODING=utf-8
mkdir -p "$OUT_DIR"

if [ "$stage" -le -1 ] && [ "$stop_stage" -ge -1 ]; then
    echo "[stage -1] 下载模型到 config.json 中的路径（已存在则跳过）"
    "$PYTHON" - "$CONFIG" FireRedTeam/FireRedASR2-LLM "Qwen2-7B-Instruct/model.safetensors.index.json" 1 <<'EOF' || exit 1
import json, subprocess, sys
from pathlib import Path
config_path, hf_repo, marker, need_repo = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4] == "1"
config = json.loads(config_path.read_text(encoding="utf-8"))

def local(key):
    # 相对路径相对于 config.json 所在目录
    value = str(config.get(key, "")).strip()
    if not value or value.startswith("YOUR_"):
        sys.exit(f"{config_path} 未填写 {key}")
    path = Path(value).expanduser()
    return path if path.is_absolute() else config_path.resolve().parent / path

if need_repo:
    repo = local("repo")
    if (repo / "fireredasr2s").is_dir():
        print(f"代码仓库已存在: {repo}")
    else:
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/FireRedTeam/FireRedASR2S", str(repo)], check=True)
model_dir = local("model_dir")
if (model_dir / marker).is_file():
    print(f"模型已存在: {model_dir}")
else:
    from huggingface_hub import snapshot_download  # 国内可先 export HF_ENDPOINT=https://hf-mirror.com
    print(f"下载 {hf_repo} -> {model_dir}", flush=True)
    snapshot_download(hf_repo, local_dir=str(model_dir), max_workers=4)
EOF
fi

if [ "$stage" -le 0 ] && [ "$stop_stage" -ge 0 ]; then
    echo "[stage 0] 解码 -> $HYP（GPU: $GPUS）"
    IFS=',' read -ra GPU_LIST <<< "$GPUS"
    PIDS=()
    for i in "${!GPU_LIST[@]}"; do
        CUDA_VISIBLE_DEVICES=${GPU_LIST[$i]} "$PYTHON" speech2text.py --config "$CONFIG" --input "$INPUT" \
            --output "$HYP" --format text --shard "$i/${#GPU_LIST[@]}" &
        PIDS+=($!)
    done
    FAILED=0
    for i in "${!PIDS[@]}"; do
        wait "${PIDS[$i]}" || { echo "[ERROR] GPU ${GPU_LIST[$i]} 任务失败"; FAILED=1; }
    done
    # 无论成功失败都合并已完成的分片，重跑时只识别剩下的
    "$PYTHON" speech2text.py --config "$CONFIG" --input "$INPUT" --output "$HYP" --format text --merge || FAILED=1
    if [[ $FAILED -ne 0 ]]; then
        echo "[ERROR] 存在失败任务，重新执行同一条命令会从断点继续"
        exit 1
    fi
fi

if [ "$stage" -le 1 ] && [ "$stop_stage" -ge 1 ]; then
    echo "[stage 1] 计算 CER -> $OUT_DIR/cer"
    "$PYTHON" ../computer_wer.py --ref-text "$REF" --hyp-text "$HYP" --exp-dir "$OUT_DIR/cer" || exit 1
fi
