#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# 豆包 SeedASR 2.0 录音文件识别标准版（submit + query），音频以 Base64 上传（实测可用；官方文档只保证 audio.url）。
# 用法：python seedasr_standard.py --config config.json --input wav.list|wav.scp|x.wav [--output 结果] [--format text|json]
# 密钥写在 config.json：新版控制台 appid 填 API Key、token 留空；旧版控制台 appid 填 App ID、token 填 Access Token。
# 采样率按 WAV 头上报（8k/16k 均可）；方言由模型自动识别。

import argparse
import base64
import json
import multiprocessing as mp
import time
import uuid
import wave
from pathlib import Path

import requests
from tqdm import tqdm

import asr_io


# 新版控制台：APPID 填 API Key，TOKEN 保持为空。
# 旧版控制台：APPID 填 App ID，TOKEN 填 Access Token。
APPID = ""  # 由 --config 设置
TOKEN = ""

SUBMIT_URL = "https://openspeech.bytedance.com/api/v3/auc/bigmodel/submit"
QUERY_URL = "https://openspeech.bytedance.com/api/v3/auc/bigmodel/query"

# SeedASR 2.0 标准版；若账号开通的是 1.0，应改成 volc.bigasr.auc。
RESOURCE_ID = "volc.seedasr.auc"

REQUEST_TIMEOUT = 120
POLL_INTERVAL = 5
MAX_POLL_SECONDS = 3 * 60 * 60
MAX_QUERY_ERRORS = 5

_session = None


# config.json 中 YOUR_ 开头的值是占位符，视为未填写
def filled(value):
    value = str(value or "").strip()
    return "" if value.startswith("YOUR_") else value


def init_worker(config=None):
    global _session, APPID, TOKEN, RESOURCE_ID
    _session = requests.Session()
    if config:
        APPID = filled(config.get("appid"))
        TOKEN = filled(config.get("token"))
        RESOURCE_ID = config.get("resource_id") or RESOURCE_ID


def get_session():
    global _session
    if _session is None:
        _session = requests.Session()
    return _session


def make_headers(request_id, logid=""):
    headers = {
        "X-Api-Resource-Id": RESOURCE_ID,
        "X-Api-Request-Id": request_id,
        "X-Api-Sequence": "-1",
    }
    if TOKEN:
        headers["X-Api-App-Key"] = APPID
        headers["X-Api-Access-Key"] = TOKEN
    else:
        headers["X-Api-Key"] = APPID
    if logid:
        headers["X-Tt-Logid"] = logid
    return headers


def file_to_base64(file_path):
    with open(file_path, "rb") as file_obj:
        return base64.b64encode(file_obj.read()).decode("utf-8")


def audio_format(source):
    suffix = Path(source).suffix.lower().lstrip(".")
    return "wav" if suffix in {"", "wave"} else suffix


def wav_sample_rate(file_path):
    try:
        with wave.open(str(file_path), "rb") as wav_file:
            return wav_file.getframerate()
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"无法从 WAV 文件读取采样率: {file_path}") from exc


def recognize_one(item):
    utt, source = item

    try:
        sample_rate = wav_sample_rate(source)
        base64_data = file_to_base64(source)
    except Exception as exc:
        return False, f"{utt}\tREAD_EXCEPTION\t{exc}"

    request_id = str(uuid.uuid4())
    request_body = {
        "user": {"uid": "batch_transcriber"},
        "audio": {
            # 本地兼容性测试：标准版文档只保证 audio.url；若服务端不接受
            # audio.data，会在错误文件中保留状态码、消息和 logid。
            "data": base64_data,
            "format": audio_format(source),
            "rate": sample_rate,
        },
        "request": {
            "model_name": "bigmodel",
            "enable_itn": False,
        },
    }

    session = get_session()
    try:
        submit_response = session.post(
            SUBMIT_URL,
            json=request_body,
            headers=make_headers(request_id),
            timeout=REQUEST_TIMEOUT,
        )
    except Exception as exc:
        return False, f"{utt}\tSUBMIT_EXCEPTION\t{exc}"

    submit_code = submit_response.headers.get("X-Api-Status-Code", "")
    submit_message = submit_response.headers.get("X-Api-Message", "")
    logid = submit_response.headers.get("X-Tt-Logid", "")
    if submit_code != "20000000":
        return False, (
            f"{utt}\tSUBMIT_FAILED\tcode={submit_code}"
            f"\tmessage={submit_message}\tlogid={logid}"
            f"\thttp={submit_response.status_code}\t{submit_response.text}"
        )

    deadline = time.monotonic() + MAX_POLL_SECONDS
    consecutive_query_errors = 0

    while time.monotonic() < deadline:
        try:
            query_response = session.post(
                QUERY_URL,
                json={},
                headers=make_headers(request_id, logid),
                timeout=REQUEST_TIMEOUT,
            )
            consecutive_query_errors = 0
        except Exception as exc:
            consecutive_query_errors += 1
            if consecutive_query_errors >= MAX_QUERY_ERRORS:
                return False, f"{utt}\tQUERY_EXCEPTION\t{exc}"
            time.sleep(POLL_INTERVAL)
            continue

        code = query_response.headers.get("X-Api-Status-Code", "")
        message = query_response.headers.get("X-Api-Message", "")
        query_logid = query_response.headers.get("X-Tt-Logid", logid)

        if code == "20000000":
            try:
                result = query_response.json()
            except Exception as exc:
                return False, f"{utt}\tINVALID_JSON\t{exc}\t{query_response.text}"
            text = result.get("result", {}).get("text", "").strip()
            return True, f"{utt} {text}"

        if code in {"20000001", "20000002"}:
            time.sleep(POLL_INTERVAL)
            continue

        return False, (
            f"{utt}\tQUERY_FAILED\tcode={code}\tmessage={message}"
            f"\tlogid={query_logid}\thttp={query_response.status_code}"
            f"\t{query_response.text}"
        )

    return False, f"{utt}\tTIMEOUT\t超过 {MAX_POLL_SECONDS} 秒"


def read_input(path):
    data = []
    list_dir = Path(path).expanduser().resolve().parent
    with open(path, "r", encoding="utf-8") as file_obj:
        for line in file_obj:
            line = line.strip()
            if not line:
                continue
            wav_path = Path(line).expanduser()
            if not wav_path.is_absolute():
                wav_path = list_dir / wav_path
            data.append(str(wav_path))
    return data


def main(args):
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if not filled(config.get("appid")):
        raise SystemExit(f"配置文件 {args.config} 未填写 appid")
    items = asr_io.read_input(args.input)
    output_path = Path(args.output) if args.output else asr_io.default_output(args.input, "hyp.seedasr.standard", args.format)
    error_path = Path(str(output_path) + ".error")
    metric_path = Path(str(output_path) + ".metric")
    wav_of = dict(items)
    writer = asr_io.ResultWriter(output_path, args.format)
    todo = [item for item in items if item[0] not in writer.done]
    print(f"共 {len(items)} 条音频，已完成 {len(items) - len(todo)}，待识别 {len(todo)}")
    print(f"识别结果: {output_path}（{args.format}）")
    start_time = time.time()
    success = 0
    failed = 0

    with mp.Pool(processes=args.num_workers, initializer=init_worker, initargs=(config,), maxtasksperchild=50) as pool, \
            writer, open(error_path, "w", encoding="utf-8") as ferr:
        for ok, result in tqdm(pool.imap_unordered(recognize_one, todo), total=len(todo)):
            if ok:
                success += 1
                uttid, _, text = result.partition(" ")
                writer.write(uttid, wav_of[uttid], text)
            else:
                failed += 1
                ferr.write(result + "\n")
                ferr.flush()

    total_time = time.time() - start_time
    avg_time = total_time / len(todo) if todo else 0.0
    with open(metric_path, "w", encoding="utf-8") as file_obj:
        file_obj.write(f"total_num\t{len(items)}\n")
        file_obj.write(f"success_num\t{len(items) - len(todo) + success}\n")
        file_obj.write(f"failed_num\t{failed}\n")
        file_obj.write(f"total_time_sec\t{total_time:.6f}\n")
        file_obj.write(f"avg_time_sec\t{avg_time:.6f}\n")
        file_obj.write(f"num_workers\t{args.num_workers}\n")

    print("完成")
    print(f"成功: {success}")
    print(f"失败: {failed}")
    print(f"耗时: {total_time:.3f}s")
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="豆包 SeedASR 2.0 标准版批量识别")
    parser.add_argument("--config", required=True, help="接口配置文件（JSON），见同目录 config.json")
    asr_io.add_io_arguments(parser)
    parser.add_argument("--num_workers", type=int, default=8)
    raise SystemExit(main(parser.parse_args()))
