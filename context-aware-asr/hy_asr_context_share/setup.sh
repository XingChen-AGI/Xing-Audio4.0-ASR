#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BOOTSTRAP="${PYTHON_BOOTSTRAP:-python3}"

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "缺少 ffmpeg。macOS 可运行: brew install ffmpeg" >&2
  echo "Ubuntu/Debian 可运行: sudo apt-get install ffmpeg" >&2
  exit 1
fi

if [[ ! -x "${SCRIPT_DIR}/.venv/bin/python" ]]; then
  "${PYTHON_BOOTSTRAP}" -m venv "${SCRIPT_DIR}/.venv"
fi

"${SCRIPT_DIR}/.venv/bin/python" -m pip install -r "${SCRIPT_DIR}/requirements.txt"

if [[ ! -f "${SCRIPT_DIR}/.env" ]]; then
  cp "${SCRIPT_DIR}/.env.example" "${SCRIPT_DIR}/.env"
  echo "已生成 ${SCRIPT_DIR}/.env，请填写腾讯云密钥。"
fi

echo "环境准备完成。"
