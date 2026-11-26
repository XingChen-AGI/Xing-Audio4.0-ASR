#!/bin/bash
# ==========================================================
# eval_consistency.sh —— 单一测试集 方言翻译一致性 (qwen 评委)
# ==========================================================
# 用法(二选一):
#   # 有方言标注(评委可见方言原文):
#   bash eval_consistency.sh <待测文档> <方言标注> <普通话标注> <输出前缀>
#   # 无方言标注(评委仅看 参考+待测):
#   bash eval_consistency.sh <待测文档> <普通话标注> <输出前缀>
#
#   待测文档    每行 "<key> <机器译文>"
#   方言标注    每行 "<key> <方言原文>"      (可选; 提供则作评委上下文并驱动样本集)
#   普通话标注  每行 "<key> <参考普通话译文>"
#
# 产物:
#   <输出前缀>.eval_dialect_consistency.jsonl        逐条评分
#   <输出前缀>.eval_dialect_consistency.summary.json 汇总(一致性率/均分/分布)
#
# 口径与 test_each_dataset.sh 一致 (Qwen3.8-Max API 评委, 0-10 分制, 阈值 6)。
# 方言标注直接传原始 "key+文本", 由 tools/eval_dialect_consistency_txt.py 处理
# (无需 jsonl, 会自动识别; 省略 --source-file 时以 --mt-file 驱动样本集)。
#
# 运行前请激活含 requests/tqdm 的环境 (dst 或 slm_vllm_qwen3.5 均可)。
# ==========================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS="$SCRIPT_DIR/tools"
CONS="$TOOLS/eval_dialect_consistency_txt.py"

if [ $# -eq 4 ]; then
    PRED=$1; DIAL=$2; REF=$3; PREFIX=$4
elif [ $# -eq 3 ]; then
    PRED=$1; DIAL=""; REF=$2; PREFIX=$3
else
    echo "用法:"
    echo "  bash eval_consistency.sh <待测文档> <方言标注> <普通话标注> <输出前缀>   # 有方言标注"
    echo "  bash eval_consistency.sh <待测文档> <普通话标注> <输出前缀>             # 无方言标注"
    exit 1
fi

if [ -n "$DIAL" ]; then
    for f in "$PRED" "$DIAL" "$REF"; do
        [ -f "$f" ] || { echo "ERROR: 文件不存在: $f"; exit 1; }
    done
    cons_args=(--source-file "$DIAL" --reference-file "$REF" --mt-file "$PRED")
else
    for f in "$PRED" "$REF"; do
        [ -f "$f" ] || { echo "ERROR: 文件不存在: $f"; exit 1; }
    done
    cons_args=(--reference-file "$REF" --mt-file "$PRED")
fi

out_dir=$(dirname "$PREFIX"); mkdir -p "$out_dir"

python "$CONS" "${cons_args[@]}" \
    --output-file "${PREFIX}.eval_dialect_consistency.jsonl" \
    --summary "${PREFIX}.eval_dialect_consistency.summary.json"

python3 - "$PREFIX" <<'PY'
import json, sys
s = json.load(open(f"{sys.argv[1]}.eval_dialect_consistency.summary.json", encoding="utf-8"))
print(f"[一致性] rate={s['consistency_rate']:.2f}%  avg_score={s['avg_score']:.3f}  "
      f"total={s['total']}  consistent={s['consistent']}  error={s['error']}")
PY