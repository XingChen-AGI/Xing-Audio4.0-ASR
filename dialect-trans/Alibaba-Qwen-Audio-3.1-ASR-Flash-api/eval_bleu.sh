#!/bin/bash
# ==========================================================
# eval_bleu.sh —— 单一测试集方言翻译 BLEU
# ==========================================================
# 用法:
#   bash eval_bleu.sh <待测文档> <普通话标注> <输出.bleu>
#
#   待测文档    每行 "<key> <机器译文>"        (key+文本)
#   普通话标注  每行 "<key> <参考普通话译文>"  (key+文本)
#
# 口径与 test_each_dataset.sh 一致 (tools/compute-bleu.py, sacrebleu,
# tokenize=zh, 按 key 连接参考/预测)。
#
# 运行前请激活含 sacrebleu 的环境 (dst 或 slm_vllm_qwen3.5 均可)。
# ==========================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS="$SCRIPT_DIR/tools"

PRED=${1:-}; REF=${2:-}; OUT=${3:-}
if [ -z "$PRED" ] || [ -z "$REF" ] || [ -z "$OUT" ]; then
    echo "用法: bash eval_bleu.sh <待测文档> <普通话标注> <输出.bleu>"
    exit 1
fi
for f in "$PRED" "$REF"; do
    [ -f "$f" ] || { echo "ERROR: 文件不存在: $f"; exit 1; }
done

out_dir=$(dirname "$OUT"); mkdir -p "$out_dir"

python3 "$TOOLS/compute-bleu.py" "$REF" "$PRED" > "$OUT"

echo "[BLEU] 待测=$PRED  参考=$REF"
echo "[BLEU] 明细输出: $OUT"
grep -o 'Overall BLEU -> *[0-9.]*' "$OUT" | tail -1