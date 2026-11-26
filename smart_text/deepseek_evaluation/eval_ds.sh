#!/usr/bin/env bash
# ============================================================
# eval_ds.sh —— DeepSeek 大模型 ASR 打分统一入口
#
# 用法:
#   bash eval_ds.sh <待测文档> <reference.jsonl> <打分输出.jsonl>
#
# 说明:
#   1. 先把待测文档第二列填充到 reference 的 asr_hyp 字段（生成临时 jsonl）
#   2. 再用 deepseek_score.py 对该临时 jsonl 做 LLM 打分
#   3. 打分完成后删除临时 jsonl，只保留打分输出
#
# 依赖环境变量（开源发布版不内置任何 key/url）:
#   export DEEPSEEK_API_KEY=<你的Key>
#   export DEEPSEEK_BASE_URL=<OpenAI兼容网关地址，形如 https://xxx/v1>
#
# 可选环境变量:
#   export DEEPSEEK_MODEL=<模型名>  (默认 deepseek-v4-flash-0731-bd)
#   export MAX_WORKERS=<并发数>     (默认 50)
#
# 脚本目录（定位同目录下的两个 python 脚本）
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FILL_SCRIPT="$SCRIPT_DIR/fill_asr_hyp.py"
SCORE_SCRIPT="$SCRIPT_DIR/deepseek_score.py"

# ---- 参数校验 ----
if [ $# -ne 3 ]; then
    echo "用法: bash eval_ds.sh <待测文档> <reference> <打分输出.jsonl>"
    echo "示例: bash eval_ds.sh result.txt test_meeting_ref.jsonl scored_result.jsonl"
    exit 1
fi

TEST_DOC="$1"
REFERENCE="$2"
OUTPUT="$3"

if [ ! -f "$TEST_DOC" ]; then
    echo "错误: 待测文档不存在: $TEST_DOC"
    exit 1
fi
if [ ! -f "$REFERENCE" ]; then
    echo "错误: reference 文件不存在: $REFERENCE"
    exit 1
fi

# ---- 环境变量检查 ----
if [ -z "${DEEPSEEK_API_KEY:-}" ]; then
    echo "错误: 缺少环境变量 DEEPSEEK_API_KEY（请 export 后运行）"
    exit 1
fi
if [ -z "${DEEPSEEK_BASE_URL:-}" ]; then
    echo "错误: 缺少环境变量 DEEPSEEK_BASE_URL（请 export 后运行）"
    exit 1
fi

# 临时填充文件（输出目录内，用完即删）
TMP_FILLED="$(dirname "$OUTPUT")/.tmp_filled_$(basename "$OUTPUT").jsonl"

# ---- 步骤 1: 填充 asr_hyp ----
echo "=========================================="
echo "步骤1: 填充 asr_hyp（待测文档第二列 -> reference）"
echo "=========================================="
python3 "$FILL_SCRIPT" "$TEST_DOC" "$REFERENCE" "$TMP_FILLED"

# ---- 步骤 2: LLM 打分 ----
echo ""
echo "=========================================="
echo "步骤2: DeepSeek LLM 打分"
echo "=========================================="
python3 "$SCORE_SCRIPT" \
    --input_file "$TMP_FILLED" \
    --output_file "$OUTPUT" \
    --max_workers "${MAX_WORKERS:-50}"

# ---- 清理临时文件 ----
rm -f "$TMP_FILLED"
echo ""
echo "临时文件已清理: $TMP_FILLED"
echo "最终打分输出: $OUTPUT"
echo "汇总统计: $OUTPUT.summary.txt"