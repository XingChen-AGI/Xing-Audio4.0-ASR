import requests
import json
import os
import argparse
import re
import threading
from time import sleep
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# ================= 全局配置（需修改）=================
# 模型名称：deepseek-v4-flash 或 deepseek-v4-pro
model = "deepseek-v4-flash-0731"
# API Key：在阿里云百炼控制台「API-KEY管理」中获取
api_key = "xxx"  # <--- 【请修改】替换为你自己的阿里云百炼 API Key
# 阿里云百炼 OpenAI 兼容接口地址
base_url = "xxx"
# 并发线程数（全局默认；可用命令行 --max_workers 覆盖）
MAX_WORKERS = 50
# ===================================================

class PermanentError(Exception):
    """不可重试的永久错误（如鉴权失败）"""


def get_server_response(prompt, api_key, model_name=None):
    """通过 OpenAI 兼容接口调用 DeepSeek 模型"""
    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {api_key}'
    }

    data = {
        'model': model_name if model_name else model,
        'messages': [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.0,  # 评测建议设为0，保证输出稳定
        "top_p": 0.95,
        # deepseek-v4-flash 默认开启思考模式，可通过 reasoning_effort 调整推理强度
        # 可选值：high（默认）、max；设为 low/medium 会映射为 high
        "reasoning_effort": "high",
        # 要求返回 JSON 格式
        "response_format": {"type": "json_object"}
    }

    # 去掉末尾斜杠，避免拼出 //chat/completions 这种非法路径
    # 注意: base_url 已含 /v1, 这里只拼 /chat/completions (勿重复 /v1)
    url = f"{base_url.rstrip('/')}/v1/chat/completions"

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

            # 401/403 是鉴权问题，重试无意义，直接报错退出
            if response.status_code in (401, 403):
                raise PermanentError(
                    f"[HTTP {response.status_code}] 鉴权失败，API Key 无效或无权限，不重试: {response.text[:300]}"
                )

            # 检查响应状态
            if response.status_code != 200:
                print(f"[HTTP {response.status_code}] 错误响应: {response.text[:500]}")
                response.raise_for_status()

            # 防止网关返回 HTML 页面时抛出晦涩的 JSON 解析错误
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

def process_line(parts, effective_api_key, effective_model):
    """处理单条数据：构造 prompt -> 调用 API -> 解析打分。

    返回 (status, output_line, score)；status 为 "ok"、"error" 或 "fatal"。
    为了在线程池中安全并发，本函数不写文件，只返回结果字符串。
    """
    id_ = parts[0].strip()
    #source_dialect = parts[1].strip()
    ref_mandarin = parts[1].strip()
    mt_mandarin = parts[2].strip()

    # 评分 Prompt
    prompt = f"""你是一位精通中国各地方言和普通话的语言学专家，现在需要参与一项语音识别与机器翻译系统的质量评估工作。

**任务目标**：
请以【参考译文】为绝对的语义标准，对【待测机器翻译】的"内容准确度"进行 1-5 分的打分。
重点考察：是否出现漏字/漏词、幻觉/多字、错字/误译，以及这些错误对核心句意造成的影响。翻译的结果必须为普通话，如果翻译结果里依然包含方言的用词、语法等，则认为翻译失败，得分在2分以下。

**评分标准（1-5分，仅限整数）**：
- **5分（完全准确）**：待测文本与参考译文的语义完全等价。没遗漏、没多余、用词准确（允许同义词替换）。
- **4分（基本准确）**：存在轻微错误（如语气词缺失、非关键同音字错误），但完全不影响原句核心事实和逻辑传达。
- **3分（部分准确）**：存在明显错漏，导致部分核心信息丢失或改变。但句子大概意思依然保留，未彻底偏离原意。
- **2分（严重失真）**：存在严重翻译扭曲，与参考译文大相径庭，或遗漏了绝大部分关键信息。
- **1分（完全错误）**：内容毫无关联（严重幻觉），或意思完全相反，原意彻底丢失。

请严格输出 JSON 格式，不要包含任何其他文字：
{{
    "Score": 4,
    "Reason": "基本准确。但将方言原文中的时间状语错译，不过不影响整体句意理解。"
}}


[参考译文 (Ground Truth)]
{ref_mandarin}

[待测机器翻译 (Hypothesis)]
{mt_mandarin}
"""
    try:
        res_json = get_server_response(prompt, effective_api_key, effective_model)

        # OpenAI 兼容接口的返回格式
        # 标准结构: {"choices": [{"message": {"content": ...}}]}
        content = res_json['choices'][0]['message']['content']

        content = clean_json_content(content)
        result = json.loads(content)
        score = int(result.get("Score", 0))
        reason = result.get("Reason", "无理由").replace('\n', ' ').replace('\t', ' ')

        if score < 1 or score > 5:
            print(f"警告: 分数 {score} 超出范围，ID: {id_}")
            score = max(1, min(5, score))

        output_line = f"{id_}\t{ref_mandarin}\t{mt_mandarin}\t{score}\t{reason}\n"
        return "ok", output_line, score

    except PermanentError as e:
        # 鉴权/权限问题全局失败，重试无意义；标记为 fatal 促使主流程整体终止
        return "fatal", f"{id_}\t{ref_mandarin}\t{mt_mandarin}\tERROR\t鉴权失败: {str(e)}\n", None

    except json.JSONDecodeError as e:
        print(f"JSON解析错误 ID {id_}: {e}")
        if 'content' in locals():
            print(f"返回内容: {content[:500]}")
        return "error", f"{id_}\t{ref_mandarin}\t{mt_mandarin}\tERROR\tJSON解析失败: {str(e)}\n", None

    except KeyError as e:
        print(f"API返回格式错误 ID {id_}: {e}")
        if 'res_json' in locals():
            print(f"完整响应: {json.dumps(res_json, ensure_ascii=False)[:500]}")
        return "error", f"{id_}\t{ref_mandarin}\t{mt_mandarin}\tERROR\tAPI返回格式异常: {str(e)}\n", None

    except Exception as e:
        print(f"处理错误 ID {id_}: {e}")
        return "error", f"{id_}\t{ref_mandarin}\t{mt_mandarin}\tERROR\t{str(e)}\n", None

def main(args):
    # 使用命令行传入的参数、环境变量或全局配置（优先级依次降低）
    effective_api_key = args.api_key or os.environ.get("NEW_API_KEY", "") or api_key
    effective_model = args.model if args.model else model
    effective_base_url = args.base_url if args.base_url else base_url
    max_workers = args.max_workers if args.max_workers else MAX_WORKERS

    if not effective_api_key:
        print("错误：需要API Key。请通过 --api_key 参数提供、或设置环境变量 NEW_API_KEY、或在脚本中设置。")
        return

    print(f"使用模型: {effective_model}")
    print(f"API地址: {effective_base_url}")
    print(f"并发数: {max_workers}")

    format_error_count = 0

    print(f"正在读取: {args.input_file}")
    with open(args.input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # 先解析出所有合法行（保留输入顺序）
    task_parts = []
    for line in lines:
        line = line.strip('\n')
        if not line:
            continue
        parts = line.split('\t')
        if len(parts) < 3:
            format_error_count += 1
            print(f"格式错误: 行内容只有 {len(parts)} 列")
            continue
        task_parts.append(parts)

    results = [None] * len(task_parts)
    stat = {"total_score": 0.0, "valid_count": 0, "error_count": 0, "fatal": None}
    lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(process_line, parts, effective_api_key, effective_model): idx
            for idx, parts in enumerate(task_parts)
        }
        for fut in tqdm(as_completed(future_to_idx), total=len(task_parts)):
            idx = future_to_idx[fut]
            status, output_line, score = fut.result()
            results[idx] = output_line
            with lock:
                if status == "ok":
                    stat["valid_count"] += 1
                    stat["total_score"] += score
                elif status == "fatal":
                    stat["error_count"] += 1
                    if stat["fatal"] is None:
                        stat["fatal"] = output_line.strip()
                else:
                    stat["error_count"] += 1

    # 按输入顺序写出
    with open(args.output_file, 'w', encoding="utf-8") as fo:
        fo.write("id\treference_mandarin\tmachine_translation\tscore\treason\n")
        for output_line in results:
            if output_line is not None:
                fo.write(output_line)

    total_score = stat["total_score"]
    valid_count = stat["valid_count"]
    error_count = stat["error_count"]

    if stat["fatal"] is not None:
        print(f"\n全局鉴权/权限错误（继续重试无意义）: {stat['fatal']}")

    print("\n" + "="*50)
    print(f"【评测完成】有效数据: {valid_count} 条 | API报错: {error_count} 条 | 格式错误: {format_error_count} 条")

    if valid_count > 0:
        avg_score = total_score / valid_count
        print("-" * 50)
        print(f"📊 机器翻译综合准确度平均分: {avg_score:.2f} / 5.00")
        print("-" * 50)
        print(f"结果已保存至: {args.output_file}")
    print("="*50)

    # 【新增】把整体评测结果（汇总统计）也写入文件，与明细输出同目录
    avg_score = total_score / valid_count if valid_count > 0 else None
    summary_lines = [f"【评测完成】有效数据: {valid_count} 条 | API报错: {error_count} 条 | 格式错误: {format_error_count} 条"]
    if avg_score is not None:
        summary_lines.append(f"机器翻译综合准确度平均分: {avg_score:.2f} / 5.00")
    summary_lines.append(f"结果明细已保存至: {args.output_file}")
    summary_file = args.output_file + ".summary.txt"
    with open(summary_file, "w", encoding="utf-8") as fs:
        print("=" * 50, file=fs)
        for line in summary_lines:
            print(line, file=fs)
        print("=" * 50, file=fs)
    print(f"汇总结果已保存至: {summary_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="阿里云百炼 - DeepSeek 机器翻译质量评估工具")
    parser.add_argument("--input_file", type=str, required=True, help="输入的TXT文件，需为Tab键分隔的3列 (id, reference_mandarin, machine_translation)")
    parser.add_argument("--output_file", type=str, required=True, help="输出保存路径")
    parser.add_argument("--api_key", type=str, help="API Key（也可用环境变量 NEW_API_KEY 或在脚本中设置）")
    parser.add_argument("--model", type=str, default="deepseek-v4-flash-0731", help="模型名称: deepseek-v4-flash 或 deepseek-v4-pro")
    parser.add_argument("--base_url", type=str, default="", help="API基础URL")
    parser.add_argument("--max_workers", type=int, default=MAX_WORKERS, help=f"并发线程数（默认 {MAX_WORKERS}）")

    args = parser.parse_args()
    main(args)
