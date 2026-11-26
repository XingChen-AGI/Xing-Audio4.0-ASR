#!/bin/bash
# ==========================================================
# eval_ds.sh —— 单一测试集 方言翻译 ds 分数 (DeepSeek 评委)
# ==========================================================
# 用法(二选一):
#   # 有方言标注(评委可见方言原文):
#   bash eval_ds.sh <待测文档> <方言标注> <普通话标注> <输出前缀>
#   # 无方言标注(评委仅看 参考+待测):
#   bash eval_ds.sh <待测文档> <普通话标注> <输出前缀>
#
#   待测文档    每行 "<key> <机器译文>"
#   方言标注    每行 "<key> <方言原文>"      (可选)
#   普通话标注  每行 "<key> <参考普通话译文>"
#
# 产物:
#   <输出前缀>.eval_ds.tsv         送评委的输入(有方言 4 列 / 无方言 3 列)
#   <输出前缀>.eval_ds.score.tsv   逐条评分(含 score/reason)
#
# 口径与 test_each_dataset.sh 一致:
#   有方言: tools/build_ast_eval_tsv_txt.py      -> tools/aliyun-ds4_ori.py
#   无方言: tools/build_ast_eval_tsv_nodialect.py -> tools/new-ds4_nodialect_worker.py
# 方言标注直接传原始 "key+文本" (无需 jsonl)。
#
# 运行前请激活含 requests/tqdm 的环境。
# ==========================================================
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLS="$SCRIPT_DIR/tools"

if [ $# -eq 4 ]; then
    PRED=$1; DIAL=$2; REF=$3; PREFIX=$4
elif [ $# -eq 3 ]; then
    PRED=$1; DIAL=""; REF=$2; PREFIX=$3
else
    echo "用法:"
    echo "  bash eval_ds.sh <待测文档> <方言标注> <普通话标注> <输出前缀>   # 有方言标注"
    echo "  bash eval_ds.sh <待测文档> <普通话标注> <输出前缀>             # 无方言标注"
    exit 1
fi

out_dir=$(dirname "$PREFIX"); mkdir -p "$out_dir"
tsv="${PREFIX}.eval_ds.tsv"

if [ -n "$DIAL" ]; then
    for f in "$PRED" "$DIAL" "$REF"; do
        [ -f "$f" ] || { echo "ERROR: 文件不存在: $f"; exit 1; }
    done
    python3 "$TOOLS/build_ast_eval_tsv_txt.py" \
        --source-file "$DIAL" \
        --reference-file "$REF" \
        --mt-file "$PRED" \
        --output-file "$tsv"
    python "$TOOLS/eval_score_ds.py" \
        --input_file "$tsv" \
        --output_file "${PREFIX}.eval_ds.score.tsv"
else
    for f in "$PRED" "$REF"; do
        [ -f "$f" ] || { echo "ERROR: 文件不存在: $f"; exit 1; }
    done
    python3 "$TOOLS/build_ast_eval_tsv_nodialect.py" \
        --reference-file "$REF" \
        --mt-file "$PRED" \
        --output-file "$tsv"
    python "$TOOLS/eval_score_ds_nodialect.py" \
        --input_file "$tsv" \
        --output_file "${PREFIX}.eval_ds.score.tsv"
fi

# ds.score.tsv 列布局随评委脚本不同, 按表头定位 "score" 列再取均值
awk -F'\t' 'NR==1{for(i=1;i<=NF;i++) if($i=="score") c=i}
            NR>1 && c && $c!="" {s+=$c; n++}
            END{if(n>0) printf "[ds] score=%.4f (n=%d)\n", s/n, n}' \
    "${PREFIX}.eval_ds.score.tsv"