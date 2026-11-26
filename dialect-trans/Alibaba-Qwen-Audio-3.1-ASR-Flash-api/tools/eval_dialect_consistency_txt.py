#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_dialect_consistency.py —— 方言翻译「一致性」评测（Qwen3.8-Max 评委，0-10 分制）
====================================================================================
对应指标：Dialect consistency（AST 任务：方言 → 普通话翻译）

指标定义（据论文 rubric）：
  - 评委模型 Qwen3.8-Max 对每条 utterance 按统一 0-10 分 rubric 打分：
      第 1 步 语义保真度：核心意图是否保留；关键信息（动作、实体、数字、否定、
                          逻辑关系）是否准确。
      第 2 步 任务符合度（AST）：输出应为自然流畅的普通话译文，不得残留未翻译
                          的方言表达（方言残留扣分），且不应漏译或夹带无关内容。
  - 单条得分 s_i >= 阈值（默认 6）记为「一致」(consistent)。
  - 一致性率 Consistency = 100 / N * Σ_{i=1..N} 1[s_i >= 6]
    （N 为 utterance 总数；未评到分/出错/hyp 为空者按 s_i=0 计入，即不一致）

API 调用：
  - 固定 system 前缀（rubric）命中上下文缓存，摊薄成本
  - --batch 把多条样本合并为一次请求；ThreadPoolExecutor 线程级并发
  - 429 限流自动退避重试

输入：三文件模式（默认，接口对齐 translate-vllm-qwen38.py），按 id 连接：
  --reference-file  参考普通话译文，每行 id<TAB>text（也兼容空格分隔）  [必需]
  --mt-file         待评机器翻译译文，每行 id<TAB>text（也兼容空格分隔）  [必需]
  --source-file     jsonl，每行含 key 与 query（方言原文）  [可选]
                    提供：作为评委上下文（方言原文），并驱动样本集与顺序；
                    省略：以 --mt-file 驱动样本集，仅凭 ref + mt 评分。
或：单文件模式（--input jsonl），字段名可用 --key_field/--src_field/--ref_field/--hyp_field
    覆盖，默认 key / src / ref / hyp。

输出：
  --output-file / --output   jsonl，逐行：key / source_dialect / ref_mandarin /
                            mt_mandarin / score / consistent / reason
  --summary                  汇总 json（一致性率、均分、分数分布、有效/错误条数）

用法：
  python eval_dialect_consistency.py \
      --source-file src.jsonl --reference-file ref.txt --mt-file mt.txt \
      --output-file eval.jsonl --summary eval.summary.json \
      --batch 20 --max_workers 50 \
      --model qwen3.8-max --base_url xxx --api_key sk-xxx
"""

import os
import re
import json
import argparse
from time import sleep
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

# ================= 全局默认配置（命令行可覆盖）=================
model = "qwen3.8-max"
api_key = "xxx"
base_url = "xxx"
MAX_WORKERS_DEFAULT = 50
THRESHOLD_DEFAULT = 6
# =============================================================


def get_server_response(messages, api_key, model_name=None, base_url_=None,
                        max_tokens=4096):
    """通过 OpenAI 兼容接口调用评委模型（同 aliyun_ds4_concurrent.py）。"""
    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {api_key}'
    }
    data = {
        'model': model_name if model_name else model,
        'messages': messages,
        'max_completion_tokens': max_tokens,
        "temperature": 0,          # 评分设为 0，保证稳定可复现
        "top_p": 0.95,
        "thinking": {"type": "disabled"},
        "reasoning_effort": "none",
    }
    effective_url = base_url_ if base_url_ else base_url
    url = f"{effective_url.rstrip('/')}/v1/chat/completions"

    max_retries = 5
    retry_delay = 2
    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, json=data, timeout=60)
            if response.status_code == 429:
                print(f"[429] 请求频率超限，等待 {retry_delay} 秒后重试...")
                sleep(retry_delay)
                retry_delay *= 2
                continue
            if response.status_code != 200:
                print(f"[HTTP {response.status_code}] 错误响应: {response.text[:500]}")
                response.raise_for_status()
            return response.json()
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"[重试 {attempt+1}/{max_retries}] 错误: {e}，等待 {retry_delay} 秒...")
                sleep(retry_delay)
                retry_delay *= 2
            else:
                raise e


# 固定评测 system prompt（统一 0-10 rubric，AST 任务）。固定前缀 → 命中上下文缓存。
EVAL_SYSTEM = """# Role
你是方言翻译质量评估专家，负责评测「方言 → 普通话」翻译（AST）的一致性。

# Scoring Rubric（统一 0-10 分制）
对每条样本分两步评估：
1) 语义保真度：核心意图是否保留；关键信息是否准确，包括动作、实体、数字、否定、
   逻辑关系等。
2) 任务符合度（AST）：待评译文应为自然、流畅的普通话译文；不得残留未翻译的方言
   表达（方言残留要扣分）；不得漏译、增译或夹带与原文无关的内容。

# Score Bands
- 9-10：语义完全保真，普通话自然流畅，无方言残留、无漏译。
- 7-8 ：语义基本保真，普通话自然，仅有极轻微瑕疵。
- 6   ：语义大体正确，但存在明显瑕疵（少量方言残留或轻微漏译），仍判为「一致」。
- 4-5 ：语义部分流失，或存在较明显的方言残留 / 漏译。
- 1-3 ：语义大量流失，或严重方言残留 / 基本未完成翻译。
- 0   ：完全无关、完全未翻译、空白或与原文语义矛盾。

# Output
对每个样本独立给出 0-10 的整数分，并给出一句不超过 20 字的简短理由。
严格按下面格式逐行输出，不要输出任何其它文字：
序号|分数|理由
"""


# ---------------- 输入加载 ----------------

def load_id_text_file(path):
    """读取 'id<TAB>text' 文件（兼容空格分隔），返回 {id: text}。
    与 translate-vllm-qwen38.py 的 load_id_text_file 行为一致：优先按 tab 切分，
    否则按任意空白切分一次，保留文本中的 tab。"""
    values = {}
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.rstrip("\r\n")
            if not ln.strip():
                continue
            parts = ln.split("\t", 1) if "\t" in ln else ln.split(None, 1)
            if len(parts) != 2 or not parts[0].strip():
                continue
            values[parts[0].strip()] = parts[1].strip()
    return values


def load_source_file(path):
    """读取方言原文 source, 返回 [(key, dialect_text), ...]。
    自动识别 jsonl(行首 '{', 取 key/query) 或纯文本 "key<空白>文本"。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.rstrip("\r\n")
            if not ln.strip():
                continue
            s = ln.strip()
            if s.startswith("{"):
                obj = json.loads(s)
                key = str(obj.get("key", "")).strip()
                src = str(obj.get("query", obj.get("text", obj.get("src", ""))) or "")
                if key:
                    rows.append((key, src))
            else:
                parts = ln.split("\t", 1) if "\t" in ln else ln.split(None, 1)
                if len(parts) == 2 and parts[0].strip():
                    rows.append((parts[0].strip(), parts[1].strip()))
    return rows


def load_examples(args):
    """加载评测样本，返回 list of (raw_obj, key, src, ref, hyp)。

    三文件模式（--source-file/--reference-file/--mt-file）：按 id 连接；
    单文件模式（--input jsonl）：字段名可配。
    """
    rows = []
    if args.input:
        with open(args.input, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                key = str(obj.get(args.key_field, ""))
                src = str(obj.get(args.src_field, "") or "")
                ref = str(obj.get(args.ref_field, "") or "")
                hyp = str(obj.get(args.hyp_field, "") or "")
                rows.append((obj, key, src, ref, hyp))
        return rows

    refs = load_id_text_file(args.reference_file)
    mts = load_id_text_file(args.mt_file)
    if args.source_file:
        for key, src in load_source_file(args.source_file):
            rows.append((None, key, src, refs.get(key, ""), mts.get(key, "")))
    else:
        # 未提供 --source-file：以 --mt-file 驱动样本集，按 id 关联参考译文；
        # 方言原文从 prompt 中省略（仅凭 ref + mt 评分）。
        for key, hyp in mts.items():
            rows.append((None, key, "", refs.get(key, ""), hyp))
    return rows


# ---------------- Prompt 构造与解析 ----------------

def _fmt_block(idx, src, ref, hyp):
    """把一条样本格式化为 prompt 中的一段（缺失的段自动省略）。"""
    lines = [f"【第{idx}条】"]
    if src:
        lines.append(f"方言原文：{src}")
    if ref:
        lines.append(f"参考普通话译文：{ref}")
    lines.append(f"待评译文：{hyp}")
    return "\n".join(lines)


def build_user_content(items):
    """items: list of (idx, src, ref, hyp)，拼成一次请求的 user 内容。"""
    instr = ("请对下列每条样本按 rubric 打分。严格每条输出一行，格式为：\n"
             "序号|分数|理由\n"
             "分数为 0-10 的整数，顺序与下方样本编号一致。\n\n")
    blocks = [_fmt_block(i, s, r, h) for i, s, r, h in items]
    return instr + "\n\n".join(blocks)


def parse_batch(content):
    """解析 '序号|分数|理由' 行，返回 {序号: (score:int, reason:str)}。"""
    out = {}
    for line in content.strip().splitlines():
        line = line.strip()
        if "|" not in line:
            continue
        parts = line.split("|", 2)
        try:
            idx = int(re.sub(r"[^0-9]", "", parts[0]))
        except ValueError:
            continue
        try:
            score = int(re.sub(r"[^0-9]", "", parts[1]))
        except ValueError:
            continue
        score = max(0, min(10, score))
        reason = parts[2].strip() if len(parts) > 2 else ""
        out[idx] = (score, reason)
    return out


def process_chunk(chunk, api_key, model_name, base_url_, max_tokens):
    """评测一个 chunk（list of (gi, key, src, ref, hyp)），一次 API 请求。
    返回 {gi: (score, reason, error)}。hyp 为空直接记 0 分，不调 API。"""
    results = {}
    non_empty = []
    for gi, key, src, ref, hyp in chunk:
        if hyp.strip():
            non_empty.append((gi, key, src, ref, hyp))
        else:
            results[gi] = (0, "待评译文为空，判为不一致", "")
    if not non_empty:
        return results

    items = [(j + 1, src, ref, hyp) for j, (gi, k, src, ref, hyp) in enumerate(non_empty)]
    messages = [
        {"role": "system", "content": EVAL_SYSTEM},
        {"role": "user", "content": build_user_content(items)},
    ]
    try:
        res_json = get_server_response(messages, api_key, model_name, base_url_, max_tokens)
        content = res_json['choices'][0]['message']['content'].strip()
        if content.startswith("```"):
            content = re.sub(r'^```(?:json|text)?\s*', '', content)
            content = content.strip("`").strip()
        parsed = parse_batch(content)
        for j, (gi, k, src, ref, hyp) in enumerate(non_empty):
            hit = parsed.get(j + 1)
            if hit is None:
                results[gi] = (0, "", "解析失败: 未返回该条分数")
            else:
                results[gi] = (hit[0], hit[1], "")
        return results
    except KeyError as e:
        for gi, k, src, ref, hyp in non_empty:
            results[gi] = (0, "", f"API返回格式错误: {e}")
        return results
    except Exception as e:
        for gi, k, src, ref, hyp in non_empty:
            results[gi] = (0, "", str(e))
        return results


def main(args):
    effective_api_key = args.api_key if args.api_key else api_key
    effective_model = args.model if args.model else model
    effective_base_url = args.base_url if args.base_url else base_url

    if not effective_api_key:
        print("错误：需要 API Key。请通过 --api_key 参数提供或在脚本中设置。")
        return

    if not args.input and not (args.reference_file and args.mt_file):
        print("错误：需提供 --input（单文件模式），或同时提供 "
              "--reference-file/--mt-file（三文件模式；--source-file 可选）。")
        return

    print(f"使用模型: {effective_model} | API地址: {effective_base_url}")
    print(f"批量: {args.batch} | 并发: {args.max_workers} | 阈值: {args.threshold} | max_tokens: {args.max_tokens}")

    if args.input:
        print(f"正在读取(单文件模式): {args.input}")
    else:
        print(f"正在读取(三文件模式): source={args.source_file} ref={args.reference_file} mt={args.mt_file}")
    rows = load_examples(args)
    total = len(rows)
    print(f"共加载 {total} 条样本")
    if total == 0:
        print("输入为空，退出。")
        return

    out_dir = os.path.dirname(args.output_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    indexed = [(gi, k, s, r, h) for gi, (obj, k, s, r, h) in enumerate(rows)]
    chunks = [indexed[i:i + args.batch] for i in range(0, total, args.batch)]
    print(f"切分为 {len(chunks)} 个 batch（每批最多 {args.batch} 条）")

    all_results = {}
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = [executor.submit(process_chunk, c, effective_api_key, effective_model,
                                   effective_base_url, args.max_tokens) for c in chunks]
        with tqdm(total=total, desc="评测进度") as pbar:
            for fut in as_completed(futures):
                res = fut.result()
                all_results.update(res)
                pbar.update(len(res))

    # 回写 jsonl（逐行：key / source_dialect / ref_mandarin / mt_mandarin / score / consistent / reason）
    n_valid = 0
    n_error = 0
    n_empty = 0
    scores = []
    with open(args.output_file, "w", encoding="utf-8") as fo:
        for gi in range(total):
            obj, key, src, ref, hyp = rows[gi]
            score, reason, err = all_results[gi]
            out_obj = dict(obj) if isinstance(obj, dict) else {}
            out_obj.update({
                "key": key,
                "source_dialect": src,
                "ref_mandarin": ref,
                "mt_mandarin": hyp,
                "score": score,
                "consistent": bool(score >= args.threshold),
                "reason": reason,
            })
            if err:
                out_obj["error"] = err
            fo.write(json.dumps(out_obj, ensure_ascii=False) + "\n")
            fo.flush()
            scores.append(score)
            if err:
                n_error += 1
            elif not hyp.strip():
                n_empty += 1
            else:
                n_valid += 1

    # 一致性率 = 100/N * Σ 1[s_i >= threshold]（N=总数，出错/空样本按 0 计入）
    n_consistent = sum(1 for s in scores if s >= args.threshold)
    consistency = 100.0 * n_consistent / total if total else 0.0
    avg_score = sum(scores) / total if total else 0.0
    dist = {str(k): sum(1 for s in scores if s == k) for k in range(11)}

    summary = {
        "metric": "dialect_consistency_ast",
        "model": effective_model,
        "threshold": args.threshold,
        "total": total,
        "valid": n_valid,
        "empty_hyp": n_empty,
        "error": n_error,
        "consistent": n_consistent,
        "consistency_rate": round(consistency, 4),
        "avg_score": round(avg_score, 4),
        "score_distribution": dist,
        "source_file": args.source_file or "",
        "reference_file": args.reference_file or "",
        "mt_file": args.mt_file or "",
        "output_file": args.output_file,
    }
    if args.summary:
        s_dir = os.path.dirname(args.summary)
        if s_dir:
            os.makedirs(s_dir, exist_ok=True)
        with open(args.summary, "w", encoding="utf-8") as fs:
            json.dump(summary, fs, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print(f"【方言翻译一致性评测 · AST】模型: {effective_model}")
    print(f"  总数 N = {total} | 有效: {n_valid} | 空译: {n_empty} | 出错: {n_error}")
    print(f"  一致条数 (s>= {args.threshold}): {n_consistent}")
    print(f"  一致性率 Consistency = {consistency:.2f} %")
    print(f"  平均分 = {avg_score:.3f}")
    print(f"  分数分布: {dist}")
    print(f"  逐条结果: {args.output_file}")
    if args.summary:
        print(f"  汇总指标: {args.summary}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="方言翻译一致性评测（Qwen 评委，0-10 分制，AST 任务）")
    # 三文件模式（对齐 translate-vllm-qwen38.py）
    parser.add_argument("--source-file", "--source_file", dest="source_file", default="",
                        help="[可选] 方言原文：jsonl(每行含 key 与 query) 或纯文本 "
                             "'key<空白>文本'（自动识别）。提供则作为评委上下文并驱动样本集；"
                             "省略则以 --mt-file 驱动")
    parser.add_argument("--reference-file", "--reference_file", dest="reference_file", default="",
                        help="参考普通话译文：每行 id<TAB>text（兼容空格分隔）")
    parser.add_argument("--mt-file", "--mt_file", dest="mt_file", default="",
                        help="待评机器翻译译文：每行 id<TAB>text（兼容空格分隔）")
    parser.add_argument("--output-file", "--output_file", "--output", dest="output_file", required=True,
                        help="逐条评测结果 jsonl 输出路径")
    # 单文件模式（可选）
    parser.add_argument("--input", "--input-file", "--input_file", dest="input", default="",
                        help="单文件模式：输入 jsonl（与三文件模式二选一）")
    parser.add_argument("--key_field", type=str, default="key", help="单文件模式 key 字段名（默认 key）")
    parser.add_argument("--src_field", type=str, default="src", help="单文件模式方言原文字段名（默认 src）")
    parser.add_argument("--ref_field", type=str, default="ref", help="单文件模式参考译文字段名（默认 ref）")
    parser.add_argument("--hyp_field", type=str, default="hyp", help="单文件模式待评译文字段名（默认 hyp）")
    # 通用
    parser.add_argument("--summary", type=str, default="", help="汇总指标 json 输出路径（可选）")
    parser.add_argument("--batch", type=int, default=20, help="每条请求合并的样本数（默认 20）")
    parser.add_argument("--max_workers", type=int, default=MAX_WORKERS_DEFAULT, help=f"并发线程数（默认 {MAX_WORKERS_DEFAULT}）")
    parser.add_argument("--max_tokens", type=int, default=4096, help="单次请求输出上限 token 数（默认 4096）")
    parser.add_argument("--threshold", type=int, default=THRESHOLD_DEFAULT, help=f"判定一致的分数阈值（默认 {THRESHOLD_DEFAULT}）")
    parser.add_argument("--api_key", type=str, help="API Key（默认用脚本内全局配置）")
    parser.add_argument("--model", type=str, default="qwen3.8-max", help="评委模型名（默认 qwen3.8-max）")
    parser.add_argument("--base_url", type=str, default="", help="API 基础 URL（无需带 /v1）")
    args = parser.parse_args()
    main(args)
