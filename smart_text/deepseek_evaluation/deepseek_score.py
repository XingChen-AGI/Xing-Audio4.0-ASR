#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
deepseek_score.py —— DeepSeek 大模型 ASR 质量打分（开源版）

本脚本为开源发布版本，不包含任何真实 API Key 或 URL。
调用方必须通过环境变量提供，否则无法运行：
    export DEEPSEEK_API_KEY=<你的Key>
    export DEEPSEEK_BASE_URL=<OpenAI兼容网关地址，形如 https://xxx/v1>
    export DEEPSEEK_MODEL=<模型名>   （可选，默认 deepseek-v4-flash-0731-bd）

用法:
    python3 deepseek_score.py --input_file <填充后的jsonl> --output_file <打分输出jsonl> [--max_workers N]

说明:
    - 输入为 reference + asr_hyp 并存的 jsonl。
    - 对每条 asr_hyp 相对 reference 进行语义忠实度/表达流畅度/综合易懂性打分（0/1/3/5）。
    - 输出带 score_* 字段的新 jsonl，并在同目录生成 .summary.txt 汇总。
    - 鉴权失败（401/403）会立即终止，不再无意义重试。
"""
import argparse
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import sleep

import requests
from tqdm import tqdm


class PermanentError(Exception):
    """不可重试的永久错误（如鉴权失败）"""


def get_server_response(prompt, api_key, model_name, base_url_api):
    """通过 OpenAI 兼容接口调用 DeepSeek 模型（并发安全，仅返回结果）"""
    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {api_key}',
    }
    data = {
        'model': model_name,
        'messages': [{"role": "user", "content": prompt}],
        'temperature': 0.0,   # 评测建议为 0，保证输出稳定
        'top_p': 0.95,
        'response_format': {"type": "json_object"},
    }

    effective_base = (base_url_api or '').rstrip('/')
    url = f"{effective_base}/chat/completions"

    max_retries = 5
    retry_delay = 2
    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, json=data, timeout=30)

            if response.status_code == 429:
                print(f"[429] 请求频率超限，等待 {retry_delay} 秒后重试...")
                sleep(retry_delay)
                retry_delay *= 2
                continue

            # 401/403 是鉴权问题，重试无意义，直接抛永久错误
            if response.status_code in (401, 403):
                raise PermanentError(
                    f"[HTTP {response.status_code}] 鉴权失败，API Key 无效或无权限，不重试: {response.text[:300]}"
                )

            if response.status_code != 200:
                print(f"[HTTP {response.status_code}] 错误响应: {response.text[:500]}")
                response.raise_for_status()

            content_type = response.headers.get('Content-Type', '')
            if 'application/json' not in content_type:
                raise ValueError(
                    f"返回非JSON内容 (Content-Type: {content_type}): {response.text[:200]}"
                )

            return response.json()

        except PermanentError:
            raise
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"[重试 {attempt+1}/{max_retries}] 错误: {e}，等待 {retry_delay} 秒...")
                sleep(retry_delay)
                retry_delay *= 2
            else:
                raise e


def clean_json_content(content):
    """清洗返回的 Markdown 格式，提取纯 JSON"""
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r'^```json\s*', '', content)
        content = re.sub(r'^```\s*', '', content)
        content = content.strip("`").strip()
    content = content.replace("```json", "").replace("```", "")
    return content.strip()


ASR_PROMPT_TEMPLATE = """你是一名严格的语言评估专家。请基于【参考文本】（Ground Truth），对【ASR文本】进行打分。

**打分规则**：
请仅使用 **0, 1, 3, 5** 这四个特定分值进行打分（严禁使用其他数字或小数）。

**评分标准 (Rubric)**：

**1. 语义忠实度 (Fidelity) —— 核心信息是否准确？**
- **5分 (完美)**：核心信息（数字、人名、地名、时间、否定词）与参考文本**完全一致**。即便有错别字，也是不影响歧义的同音字。
- **3分 (合格)**：大意正确，但存在**非关键性**的语义偏差（例如漏掉了修饰词，或者错别字稍微影响了理解但能猜出来）。
- **1分 (严重错误)**：**关键信息错误**（如“三百万”变“三万”、“不去”变“去”），或者出现了严重的幻觉。
- **0分 (完全失败)**：内容与参考文本完全无关，或为空。

**2. 表达流畅度 (Fluency) —— 是否更符合人类阅读习惯，更方便阅读？**
- **5分 (优秀)**：句子完全通顺，**没有**任何口语废话（嗯、啊、那个、就是）、没有口吃性重复。符合规范的书面语表达。
- **3分 (尚可)**：句子基本通顺，但**残留**了少量的口语废话，或者语序稍微有点啰嗦，但不影响快速阅读。
- **1分 (差劲)**：充满口语废话、结巴、重复（如“那个那个...我想...我想”），阅读体验极差。
- **0分 (不可读)**：语序混乱，无法通读。

**3. 综合易懂性 (Overall) —— 最终评价**
- **5分**：信息极度准确且阅读非常顺畅。
- **3分**：信息基本准确，阅读稍有瑕疵。
- **1分**：信息有误或阅读困难。
- **0分**：完全不可用。

请严格输出 JSON 格式：
{{
    "ASR": {{
        "Fidelity": 3,
        "Fluency": 1,
        "Overall": 1,
        "Reason": "虽然大意对了，但关键数字错了，且口语废话太多。"
    }}
}}

[参考文本]
{ref}

[ASR文本]
{hyp}
"""


def process_line(data, api_key, model, base_url):
    """处理单条数据：构造 prompt -> 调用 API -> 解析打分。

    返回 (status, output_line, scores)：
    - status="ok"   时，output_line 是带评分字段的新 JSONL 行，scores 是 {fidelity, fluency, overall}；
    - status="error" 时，output_line 为 None，scores 为 None。
    线程池并发安全：本函数不写文件，只返回结果。
    """
    ref = data.get('reference', '')
    hyp = data.get('asr_hyp', '')
    prompt = ASR_PROMPT_TEMPLATE.format(ref=ref, hyp=hyp)

    try:
        res = get_server_response(prompt, api_key, model, base_url)
        content = res['choices'][0]['message']['content']
        content = clean_json_content(content)
        scores = json.loads(content)

        data["score_asr_fidelity"] = scores["ASR"]["Fidelity"]
        data["score_asr_fluency"] = scores["ASR"]["Fluency"]
        data["score_asr_overall"] = scores["ASR"]["Overall"]
        data["score_asr_reason"] = scores["ASR"]["Reason"]

        output_line = json.dumps(data, ensure_ascii=False) + '\n'
        return "ok", output_line, {
            "fidelity": float(scores["ASR"]["Fidelity"]),
            "fluency": float(scores["ASR"]["Fluency"]),
            "overall": float(scores["ASR"]["Overall"]),
        }
    except PermanentError:
        raise
    except KeyError as e:
        tqdm.write(f"模型输出格式不符合预期: 缺少字段 {e}")
        return "error", None, None
    except Exception as e:
        tqdm.write(f"处理错误: {e}")
        return "error", None, None


def main(args):
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "")
    model = os.environ.get("DEEPSEEK_MODEL", args.model)

    if not api_key or not base_url:
        print("错误：缺少环境变量 DEEPSEEK_API_KEY 或 DEEPSEEK_BASE_URL。")
        print("请先执行：")
        print("  export DEEPSEEK_API_KEY=<你的Key>")
        print("  export DEEPSEEK_BASE_URL=<OpenAI兼容网关地址>")
        return

    max_workers = args.max_workers or 50

    print("=" * 50)
    print("任务类型: ASR 质量评测（DeepSeek 打分）")
    print(f"使用模型: {model}")
    print(f"并发数: {max_workers}")
    print("=" * 50 + "\n")

    print(f"正在读取: {args.input_file}")
    try:
        with open(args.input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except Exception as e:
        print(f"读取文件失败: {e}")
        return

    task_data_list = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        task_data_list.append(data)

    results = [None] * len(task_data_list)
    stat = {
        "fidelity": 0.0, "fluency": 0.0, "overall": 0.0,
        "valid_count": 0, "error_count": 0,
    }
    lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(process_line, data, api_key, model, base_url): i
            for i, data in enumerate(task_data_list)
        }
        for fut in tqdm(as_completed(future_to_idx), total=len(task_data_list), desc="正在评测"):
            idx = future_to_idx[fut]
            try:
                status, output_line, scores = fut.result()
            except PermanentError as e:
                print(f"\n全局鉴权/权限错误，停止处理（继续重试无意义）: {e}")
                for f in future_to_idx:
                    f.cancel()
                break
            except Exception as e:
                stat["error_count"] += 1
                tqdm.write(f"线程异常: {e}")
                continue

            results[idx] = output_line
            with lock:
                if status == "ok":
                    stat["valid_count"] += 1
                    stat["fidelity"] += scores["fidelity"]
                    stat["fluency"] += scores["fluency"]
                    stat["overall"] += scores["overall"]
                else:
                    stat["error_count"] += 1

    with open(args.output_file, 'w', encoding="utf-8") as fo:
        for output_line in results:
            if output_line is not None:
                fo.write(output_line)

    valid_count = stat["valid_count"]
    error_count = stat["error_count"]

    print("\n" + "=" * 50)
    print(f"【评测完成】 有效数据: {valid_count} 条 | 失败: {error_count} 条")

    if error_count > 0 and valid_count == 0:
        print("【警告】全部失败。请检查 Key / URL 是否正确，或查看上方报错日志。")

    if valid_count > 0:
        print(f"\n维度\t\t测试ASR(均分)")
        print("-" * 40)
        print(f"语义忠实度\t{stat['fidelity'] / valid_count:.2f}")
        print(f"表达流畅度\t{stat['fluency'] / valid_count:.2f}")
        print(f"综合易懂性\t{stat['overall'] / valid_count:.2f}")
        print("-" * 40)
        print(f"结果已保存至: {args.output_file}")

    print("=" * 50)

    summary_lines = [f"【评测完成】 有效数据: {valid_count} 条 | 失败: {error_count} 条"]
    if valid_count > 0:
        summary_lines.append(f"维度\t\t测试ASR(均分)")
        summary_lines.append(f"语义忠实度\t{stat['fidelity'] / valid_count:.2f}")
        summary_lines.append(f"表达流畅度\t{stat['fluency'] / valid_count:.2f}")
        summary_lines.append(f"综合易懂性\t{stat['overall'] / valid_count:.2f}")
    summary_lines.append(f"结果明细已保存至: {args.output_file}")
    summary_file = args.output_file + ".summary.txt"
    with open(summary_file, "w", encoding="utf-8") as fs:
        print("=" * 50, file=fs)
        for line in summary_lines:
            print(line, file=fs)
        print("=" * 50, file=fs)
    print(f"汇总结果已保存至: {summary_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepSeek ASR 质量评估工具（开源并发版）")
    parser.add_argument("--input_file", type=str, required=True, help="输入 JSONL（含 reference 与 asr_hyp）")
    parser.add_argument("--output_file", type=str, required=True, help="输出 JSONL 路径")
    parser.add_argument("--model", type=str, default="deepseek-v4-flash-0731-bd", help="模型名称（可用环境变量 DEEPSEEK_MODEL 覆盖）")
    parser.add_argument("--max_workers", type=int, default=50, help="并发线程数（默认 50）")
    args = parser.parse_args()
    main(args)