#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# TeleAI 星辰 ASR（XingChenASR3.3），OpenAI 兼容的 /v1/audio/transcriptions 接口，multipart 上传整段音频。
# 用法：python batch_asr.py --config config.json --input wav.list|wav.scp|x.wav [--output 结果] [--format text|json]
# 密钥写在 config.json（api_key、url、model）；已识别成功的 uttid 再次运行时会跳过。
# 音频原样上传（8k/16k 均不重采样），无语种/方言参数。Python 3.9+，只用标准库。

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import mimetypes
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
import uuid

import asr_io

# 接口地址、模型名由 --config 设置
MODEL = "XingChenASR3.3"
URL = "YOUR_ENDPOINT"
OUTPUT_NAME = "hyp.XingChenASR3.3"


# config.json 中 YOUR_ 开头的值是占位符，视为未填写
def filled(value):
    value = str(value or "").strip()
    return "" if value.startswith("YOUR_") else value


def extract_text(body, content_type):
    raw = body.decode("utf-8-sig")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        if any(t in content_type.lower() for t in ("json", "html")) or raw.lstrip().startswith(("{", "[", "<")):
            raise ValueError("接口返回内容无法解析：" + raw[:300])
        return raw
    if isinstance(data, dict) and isinstance(data.get("text"), str):
        return data["text"]
    if isinstance(data, str):
        return data
    raise ValueError("接口 JSON 缺少字符串类型的 text 字段：" + raw[:300])


def transcribe(audio, args, key):
    boundary = "BatchASR" + uuid.uuid4().hex
    suffix = audio.suffix if audio.suffix.isascii() else ".wav"
    filename = "audio" + suffix
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    prefix = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{args.model}\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f'Content-Type: {mime}\r\n\r\n'
    ).encode("utf-8")
    payload = prefix + audio.read_bytes() + f"\r\n--{boundary}--\r\n".encode("ascii")
    for attempt in range(args.retries + 1):
        request = urllib.request.Request(args.url, data=payload, method="POST", headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "multipart/form-data; boundary=" + boundary,
        })
        delay = min(60, 2 ** attempt)
        try:
            with urllib.request.urlopen(request, timeout=args.timeout) as response:
                return extract_text(response.read(), response.headers.get("Content-Type", ""))
        except urllib.error.HTTPError as error:
            detail = error.read(2048).decode("utf-8", errors="replace")
            if error.code not in (408, 429, 500, 502, 503, 504) or attempt == args.retries:
                raise RuntimeError(f"HTTP {error.code}: {detail[:500]}") from error
            try:
                delay = min(300, max(delay, float(error.headers.get("Retry-After", "0"))))
            except ValueError:
                pass
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == args.retries:
                raise
        time.sleep(delay)


def error_line(uid, status, error, key):
    detail = " ".join(str(error).replace(key, "[REDACTED]").split())
    return f"{uid}\t{status}\t{detail}"


def recognize_one(item, args, key):
    uid, source = item
    try:
        if not source.is_file():
            raise FileNotFoundError(f"音频不存在：{source}")
    except OSError as error:
        return False, uid, error_line(uid, "READ_EXCEPTION", error, key)
    try:
        return True, uid, transcribe(source, args, key)
    except ValueError as error:
        return False, uid, error_line(uid, "INVALID_RESPONSE", error, key)
    except RuntimeError as error:
        return False, uid, error_line(uid, "REQUEST_FAILED", error, key)
    except Exception as error:
        return False, uid, error_line(uid, "REQUEST_EXCEPTION", error, key)


def iter_results(items, args, key):
    # 排队的音频数不超过并发数。默认一次一个请求。
    if args.num_workers == 1:
        for item in items:
            yield recognize_one(item, args, key)
        return
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        pending = set()
        for _ in range(args.num_workers):
            item = next(iterator, None)
            if item is not None:
                pending.add(pool.submit(recognize_one, item, args, key))
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
                item = next(iterator, None)
                if item is not None:
                    pending.add(pool.submit(recognize_one, item, args, key))


def main(argv=None):
    parser = argparse.ArgumentParser(description="TeleAI XingChenASR3.3 批量识别")
    parser.add_argument("--config", required=True, help="接口配置文件（JSON），见同目录 config.json")
    asr_io.add_io_arguments(parser)
    parser.add_argument("--num_workers", "--workers", dest="num_workers", type=int, default=1,
                        help="并发数，默认 1；接口限制为 1 时请勿调高")
    parser.add_argument("--timeout", type=float, default=180, help="网络操作超时秒数，默认 180")
    parser.add_argument("--retries", type=int, default=3, help="临时错误额外重试次数，默认 3")
    args = parser.parse_args(argv)
    if args.num_workers < 1 or args.timeout <= 0 or args.retries < 0:
        parser.error("num_workers/timeout 必须大于 0，retries 不能小于 0")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    key = filled(config.get("api_key"))
    if not key:
        raise SystemExit(f"配置文件 {args.config} 未填写 api_key")
    args.url = filled(config.get("url")) or URL
    args.model = filled(config.get("model")) or MODEL

    items = asr_io.read_input(args.input)
    output_path = Path(args.output) if args.output else asr_io.default_output(args.input, OUTPUT_NAME, args.format)
    error_path = Path(str(output_path) + ".error")
    metric_path = Path(str(output_path) + ".metric")
    # 防止 --output 写错时覆盖原始音频
    if {p.resolve() for p in (output_path, error_path, metric_path)} & {wav for _, wav in items}:
        raise ValueError("输出路径不能与音频文件路径相同")
    wav_of = dict(items)
    writer = asr_io.ResultWriter(output_path, args.format)
    todo = [item for item in items if item[0] not in writer.done]
    print(f"共 {len(items)} 条音频，已完成 {len(items) - len(todo)}，待识别 {len(todo)}", flush=True)
    print(f"识别结果: {output_path}（{args.format}）\n错误日志: {error_path}\n统计信息: {metric_path}", flush=True)
    started = time.perf_counter()
    success, failed = 0, 0
    with writer, error_path.open("w", encoding="utf-8", newline="\n") as ferr:
        for ok, uid, result in iter_results(todo, args, key):
            if ok:
                success += 1
                writer.write(uid, wav_of[uid], result)
            else:
                failed += 1
                ferr.write(result + "\n")
                ferr.flush()
                print(result, file=sys.stderr, flush=True)
            print(f"[{success + failed}/{len(todo)}] 成功 {success}，失败 {failed}", flush=True)
    elapsed = time.perf_counter() - started
    average = elapsed / len(todo) if todo else 0.0
    with metric_path.open("w", encoding="utf-8", newline="\n") as metric:
        metric.write(f"total_num\t{len(items)}\n")
        metric.write(f"success_num\t{len(items) - len(todo) + success}\n")
        metric.write(f"failed_num\t{failed}\n")
        metric.write(f"total_time_sec\t{elapsed:.6f}\n")
        metric.write(f"avg_time_sec\t{average:.6f}\n")
        metric.write(f"num_workers\t{args.num_workers}\n")
    print(f"完成，成功: {success}，失败: {failed}，耗时: {elapsed:.3f}s", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n已中断。再次运行会跳过已识别成功的 uttid。", file=sys.stderr)
        sys.exit(130)
    except (OSError, ValueError) as error:
        print(f"错误：{error}", file=sys.stderr)
        sys.exit(1)
