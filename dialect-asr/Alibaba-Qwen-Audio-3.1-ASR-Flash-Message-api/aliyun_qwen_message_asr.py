#!/usr/bin/env python3
"""Batch Qwen-Audio-3.1-ASR-Flash-Message over the official WebSocket API."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import uuid
import wave
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import aliyun_qwen_asr as common


DEFAULT_MODEL = "qwen-audio-3.1-asr-flash-message"
PRINT_LOCK = threading.Lock()


def websocket_endpoint(value: str) -> str:
    """Convert an account HTTP base/endpoint into its workspace WebSocket URL."""
    raw = value.strip()
    if raw.startswith("wss://"):
        parsed = urlsplit(raw)
    else:
        parsed = urlsplit(raw.replace("https://", "wss://", 1))
    if not parsed.hostname:
        raise ValueError(f"无法解析业务空间端点：{value}")
    return f"wss://{parsed.netloc}/api-ws/v1/inference"


def workspace_id_from_endpoint(endpoint: str) -> str:
    return (urlsplit(endpoint).hostname or "").split(".", 1)[0]


def resample_to_16k_with_scipy(item: common.AudioItem) -> bytes:
    try:
        import numpy as np
        from scipy.signal import resample_poly
    except ImportError as exc:
        raise common.ApiCallError(
            f"{item.sample_rate} Hz 音频需要重采样到 16000 Hz：请安装 ffmpeg，或 pip install numpy scipy",
            retryable=False,
        ) from exc
    from math import gcd

    with wave.open(str(item.audio_path), "rb") as wav:
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype("float32")
    factor = gcd(item.sample_rate, 16000)
    resampled = resample_poly(samples, 16000 // factor, item.sample_rate // factor)
    return np.clip(resampled, -32768, 32767).astype("<i2").tobytes()


def load_pcm16_16k_mono(item: common.AudioItem, ffmpeg: str) -> bytes:
    """Return headerless signed 16-bit/16 kHz/mono PCM bytes."""
    if item.sample_rate == 16000:
        with wave.open(str(item.audio_path), "rb") as wav:
            return wav.readframes(wav.getnframes())
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(item.audio_path),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        "-ar",
        "16000",
        "pipe:1",
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError:
        # 没有 ffmpeg 时用 scipy 多相滤波重采样（8k 电话音频 -> 16k），不改原文件
        return resample_to_16k_with_scipy(item)
    if completed.returncode != 0 or not completed.stdout:
        detail = completed.stderr.decode("utf-8", "replace")
        raise common.ApiCallError(
            f"ffmpeg 重采样失败: {common.safe_error_text(detail)}",
            retryable=False,
        )
    return completed.stdout


def receive_json(ws: Any) -> dict[str, Any]:
    raw = ws.recv()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise common.ApiCallError(
            f"WebSocket 返回非 JSON: {common.safe_error_text(raw)}",
            retryable=False,
        ) from exc
    if not isinstance(payload, dict):
        raise common.ApiCallError(
            f"WebSocket 返回格式异常: {common.safe_error_text(payload)}",
            retryable=False,
        )
    return payload


def event_name(payload: dict[str, Any]) -> str:
    header = payload.get("header")
    return str(header.get("event") or "") if isinstance(header, dict) else ""


def error_from_failed_event(payload: dict[str, Any]) -> common.ApiCallError:
    header = payload.get("header") if isinstance(payload.get("header"), dict) else {}
    code = header.get("error_code") or payload.get("code") or "task-failed"
    message = header.get("error_message") or payload.get("message") or payload
    quota_exhausted = common.is_quota_exhausted(code, message)
    lowered = f"{code} {message}".lower()
    credential_unusable = any(
        marker in lowered
        for marker in (
            "invalidapikey",
            "invalid api key",
            "unauthorized",
            "authentication",
            "accessdenied",
        )
    ) and not any(marker in lowered for marker in ("thrott", "limit"))
    retryable = any(
        marker in lowered
        for marker in (
            "limit",
            "thrott",
            "busy",
            "timeout",
            "tempor",
            "internal",
            "频率",
            "限流",
        )
    ) and not quota_exhausted
    return common.ApiCallError(
        f"{code}: {common.safe_error_text(message)}",
        retryable=retryable,
        quota_exhausted=quota_exhausted,
        credential_unusable=credential_unusable,
    )


def invoke_message_api(
    item: common.AudioItem,
    *,
    api_key: str,
    endpoint: str,
    model: str,
    timeout: float,
    ffmpeg: str,
    realtime_factor: float,
    chunk_milliseconds: int,
    disfluency_removal: bool,
    keep_dialect: bool,
    vad_model: str,
) -> tuple[str, dict[str, Any], float]:
    try:
        import websocket
    except ImportError as exc:
        raise RuntimeError(
            "缺少 websocket-client；请先运行：python3 -m pip install "
            "'websocket-client>=1.8.0'"
        ) from exc

    pcm = load_pcm16_16k_mono(item, ffmpeg)
    task_id = str(uuid.uuid4())
    parameters: dict[str, Any] = {
        "format": "pcm",
        "sample_rate": 16000,
        "intermediate_result_enabled": False,
        "disfluency_removal_enabled": disfluency_removal,
        "keep_dialect": keep_dialect,
        "vad_model": vad_model,
    }
    request = {
        "header": {
            "action": "run-task",
            "task_id": task_id,
            "streaming": "duplex",
        },
        "payload": {
            "task_group": "audio",
            "task": "asr",
            "function": "recognition",
            "model": model,
            "parameters": parameters,
            "input": {},
        },
    }
    headers = [
        f"Authorization: Bearer {api_key}",
        "User-Agent: teleai-asr-batch/1.0",
    ]
    workspace_id = workspace_id_from_endpoint(endpoint)
    if workspace_id:
        headers.append(f"X-DashScope-WorkSpace: {workspace_id}")

    started = time.monotonic()
    ws = None
    try:
        try:
            ws = websocket.create_connection(
                endpoint,
                header=headers,
                timeout=max(timeout, item.duration + 30.0),
                enable_multithread=True,
            )
        except websocket.WebSocketBadStatusException as exc:
            status = int(getattr(exc, "status_code", 0) or 0)
            detail = getattr(exc, "resp_body", "") or exc
            quota_exhausted = common.is_quota_exhausted(status, detail)
            raise common.ApiCallError(
                f"WebSocket 握手 HTTP {status}: {common.safe_error_text(detail)}",
                retryable=status in common.RETRYABLE_HTTP_CODES and not quota_exhausted,
                quota_exhausted=quota_exhausted,
                credential_unusable=status in {401, 403} and not quota_exhausted,
            ) from exc
        except (OSError, websocket.WebSocketException) as exc:
            raise common.ApiCallError(
                f"WebSocket 连接失败: {common.safe_error_text(exc)}",
                retryable=True,
            ) from exc

        ws.send(json.dumps(request, ensure_ascii=False))
        first = receive_json(ws)
        if event_name(first) == "task-failed":
            raise error_from_failed_event(first)
        if event_name(first) != "task-started":
            raise common.ApiCallError(
                f"等待 task-started 时收到异常事件: {common.safe_error_text(first)}",
                retryable=False,
            )

        sentences: dict[int, str] = {}
        usage: dict[str, Any] = {}
        done = threading.Event()
        receiver_errors: list[BaseException] = []

        def receiver() -> None:
            nonlocal usage
            try:
                while not done.is_set():
                    event = receive_json(ws)
                    name = event_name(event)
                    if name == "result-generated":
                        payload = event.get("payload")
                        output = payload.get("output") if isinstance(payload, dict) else None
                        sentence = output.get("sentence") if isinstance(output, dict) else None
                        if isinstance(sentence, dict) and sentence.get("sentence_end"):
                            sentence_id = int(sentence.get("sentence_id") or len(sentences) + 1)
                            text = str(sentence.get("text") or "").strip()
                            if text:
                                sentences[sentence_id] = text
                        if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
                            usage = dict(payload["usage"])
                    elif name == "task-finished":
                        payload = event.get("payload")
                        if isinstance(payload, dict) and isinstance(payload.get("usage"), dict):
                            usage = dict(payload["usage"])
                        done.set()
                    elif name == "task-failed":
                        receiver_errors.append(error_from_failed_event(event))
                        done.set()
            except BaseException as exc:  # forwarded to the request thread
                receiver_errors.append(exc)
                done.set()

        receiver_thread = threading.Thread(target=receiver, daemon=True)
        receiver_thread.start()

        bytes_per_second = 16000 * 2
        chunk_bytes = max(2, int(bytes_per_second * chunk_milliseconds / 1000))
        chunk_bytes -= chunk_bytes % 2
        for offset in range(0, len(pcm), chunk_bytes):
            if done.is_set():
                break
            chunk = pcm[offset : offset + chunk_bytes]
            ws.send_binary(chunk)
            if realtime_factor > 0:
                time.sleep((len(chunk) / bytes_per_second) * realtime_factor)

        if receiver_errors:
            raise receiver_errors[0]
        finish = {
            "header": {
                "action": "finish-task",
                "task_id": task_id,
                "streaming": "duplex",
            },
            "payload": {"input": {}},
        }
        ws.send(json.dumps(finish, ensure_ascii=False))
        if not done.wait(timeout=max(timeout, 30.0)):
            raise common.ApiCallError(
                f"发送 finish-task 后 {max(timeout, 30.0):.0f}s 未收到 task-finished",
                retryable=True,
            )
        receiver_thread.join(timeout=1.0)
        if receiver_errors:
            error = receiver_errors[0]
            if isinstance(error, common.ApiCallError):
                raise error
            raise common.ApiCallError(
                f"接收 WebSocket 结果失败: {common.safe_error_text(error)}",
                retryable=True,
            ) from error
        hypothesis = " ".join(sentences[index] for index in sorted(sentences)).strip()
        latency = time.monotonic() - started
        return hypothesis, {
            "task_id": task_id,
            "sentences": [sentences[index] for index in sorted(sentences)],
            "usage": usage,
        }, latency
    except common.ApiCallError:
        raise
    except Exception as exc:
        raise common.ApiCallError(
            f"WebSocket 请求失败: {type(exc).__name__}: {common.safe_error_text(exc)}",
            retryable=True,
        ) from exc
    finally:
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass


def process_one(
    item: common.AudioItem,
    *,
    items_dir: Path,
    credential_pool: common.CredentialPool,
    key_offset: int,
    args: argparse.Namespace,
    stop_event: threading.Event,
) -> dict[str, Any]:
    error = ""
    credentials_exhausted = False
    tried_credentials: set[int] = set()
    attempt = 0
    for attempt in range(max(args.retries + 1, credential_pool.total)):
        if stop_event.is_set():
            return {"uttid": item.uttid, "status": "stopped"}
        acquired = credential_pool.acquire(key_offset + attempt, tried_credentials)
        if acquired is None:
            credentials_exhausted = True
            stop_event.set()
            break
        credential_index, credential = acquired
        tried_credentials.add(credential_index)
        try:
            hypothesis, response, latency = invoke_message_api(
                item,
                api_key=credential.api_key,
                endpoint=credential.endpoint,
                model=args.model,
                timeout=args.timeout,
                ffmpeg=args.ffmpeg,
                realtime_factor=args.realtime_factor,
                chunk_milliseconds=args.chunk_milliseconds,
                disfluency_removal=args.disfluency_removal,
                keep_dialect=args.keep_dialect,
                vad_model=args.vad_model,
            )
            credential_pool.mark_success(credential_index)
            normalized_ref = common.normalize_zh(item.reference)
            normalized_hyp = common.normalize_zh(hypothesis)
            substitutions, deletions, insertions = common.levenshtein_counts(
                normalized_ref, normalized_hyp
            )
            record = {
                "uttid": item.uttid,
                "status": "success",
                "audio_path": str(item.audio_path),
                "duration_seconds": item.duration,
                "sample_rate": item.sample_rate,
                "submitted_sample_rate": 16000,
                "reference": item.reference,
                "hypothesis": hypothesis,
                "normalized_reference": normalized_ref,
                "normalized_hypothesis": normalized_hyp,
                "reference_characters": len(normalized_ref),
                "substitutions": substitutions,
                "deletions": deletions,
                "insertions": insertions,
                "character_errors": substitutions + deletions + insertions,
                "cer": (
                    (substitutions + deletions + insertions) / len(normalized_ref)
                    if normalized_ref
                    else None
                ),
                "latency_seconds": latency,
                "attempts": attempt + 1,
                "model": args.model,
                "credential_label": credential.label,
                "created_at": common.utc_now(),
                "response": response,
            }
            common.atomic_write_json(common.result_path(items_dir, item.uttid), record)
            return record
        except common.ApiCallError as exc:
            error = str(exc)
            if exc.quota_exhausted or exc.credential_unusable:
                reason = "quota_exhausted" if exc.quota_exhausted else "credential_unusable"
                credentials_exhausted = credential_pool.disable(credential_index, reason)
                if credentials_exhausted:
                    stop_event.set()
                    break
                continue
            if attempt >= args.retries or not exc.retryable:
                break
            time.sleep(min(20.0, (2**attempt) + random.random()))
        except Exception as exc:
            error = f"{type(exc).__name__}: {common.safe_error_text(exc)}"
            break
    record = {
        "uttid": item.uttid,
        "status": "error",
        "audio_path": str(item.audio_path),
        "duration_seconds": item.duration,
        "sample_rate": item.sample_rate,
        "reference": item.reference,
        "hypothesis": "",
        "attempts": attempt + 1,
        "model": args.model,
        "error": error,
        "error_type": "credentials_exhausted" if credentials_exhausted else "request_error",
        "credentials_exhausted": credentials_exhausted,
        "created_at": common.utc_now(),
    }
    common.atomic_write_json(common.result_path(items_dir, item.uttid), record)
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用 Qwen-Audio-3.1-ASR-Flash-Message WebSocket API 批量转写 WAV"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--input", default=None, help="wav.list / wav.scp / 单个音频；给出后不扫描 --data-dir")
    parser.add_argument("--output", default=None, help="识别结果导出文件，默认 <output-dir>/hyp.txt 或 hyp.jsonl")
    parser.add_argument("--format", choices=("text", "json"), default="text", help="text：uttid 结果；json：每行一个 JSON")
    parser.add_argument("--audio-dir", type=Path, default=None)
    parser.add_argument("--reference-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results_message"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--accounts-file", "--config", type=Path, required=True, help="账号配置文件（JSON）")
    parser.add_argument("--language-hint", default="", help="协议不提供该参数；保留以兼容批处理入口")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument(
        "--streams-per-key",
        type=int,
        default=int(os.getenv("MESSAGE_STREAMS_PER_KEY", "1")),
        help="每把 Key 同时开几路实时流；总并发 = min(--concurrency, Key 数 × 该值)",
    )
    parser.add_argument("--ffmpeg", default=os.getenv("FFMPEG", "ffmpeg"))
    parser.add_argument("--chunk-milliseconds", type=int, default=100)
    parser.add_argument(
        "--realtime-factor",
        type=float,
        default=1.0,
        help="音频发送节奏；1.0 为官方实时速率，不建议设得更小",
    )
    parser.add_argument("--disfluency-removal", action="store_true")
    parser.add_argument(
        "--keep-dialect",
        action="store_true",
        default=os.getenv("MESSAGE_KEEP_DIALECT", "0") == "1",
        help="保留方言表达；默认 false 时模型会把方言转写为普通话",
    )
    parser.add_argument(
        "--vad-model",
        choices=("near_meeting_16k", "far_field_meeting_16k"),
        default="far_field_meeting_16k",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    common.configure_io(args)
    if args.concurrency < 1:
        raise SystemExit("--concurrency 必须大于 0")
    if args.chunk_milliseconds < 20 or args.chunk_milliseconds > 500:
        raise SystemExit("--chunk-milliseconds 建议并限制在 20..500")
    if args.realtime_factor < 0:
        raise SystemExit("--realtime-factor 不能小于 0")

    data_dir = args.data_dir.expanduser().resolve()
    audio_dir = args.audio_dir.expanduser() if args.audio_dir is not None else None
    if audio_dir is not None and not audio_dir.is_absolute():
        audio_dir = data_dir / audio_dir
    reference_file = args.reference_file
    if reference_file is not None and not reference_file.is_absolute():
        reference_file = data_dir / reference_file
    items = common.discover_items(
        data_dir,
        audio_dir=audio_dir.resolve() if audio_dir is not None else None,
        reference_file=reference_file.resolve() if reference_file is not None else None,
    )
    if args.limit > 0:
        items = items[: args.limit]
    output_dir = args.output_dir.expanduser().resolve()
    accounts_file = args.accounts_file.expanduser().resolve()
    http_credentials = common.load_account_credentials(accounts_file)
    credentials = [
        common.ApiCredential(
            label=credential.label,
            endpoint=websocket_endpoint(credential.endpoint),
            api_key=credential.api_key,
        )
        for credential in http_credentials
    ]

    print(f"数据目录 : {data_dir}")
    print(f"音频目录 : {audio_dir or data_dir / 'wav'}")
    print(f"音频条数 : {len(items):,}")
    print(f"总时长   : {sum(item.duration for item in items) / 3600:.3f} 小时")
    print(f"源采样率 : {sorted({item.sample_rate for item in items})} Hz")
    print("API 输入 : 自动转为 16000 Hz / 单声道 / PCM16")
    print(f"模型     : {args.model}")
    print(f"结果目录 : {output_dir}")
    print(f"API 凭据 : {len(credentials)} 把 / {len({c.endpoint for c in credentials})} 个账号端点")
    if args.dry_run:
        print("dry-run 完成：未建立 WebSocket，也没有创建结果文件。")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    items_dir = output_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    run_items: list[common.AudioItem] = []
    skipped_success = 0
    successful_labels: set[str] = set()
    for item in items:
        old = common.read_result(common.result_path(items_dir, item.uttid))
        if old and old.get("status") == "success":
            label = str(old.get("credential_label") or "")
            if label:
                successful_labels.add(label)
        if args.retry_errors:
            if old and old.get("status") == "error":
                run_items.append(item)
        elif old and old.get("status") == "success":
            skipped_success += 1
        else:
            run_items.append(item)

    credential_pool = common.CredentialPool(credentials)
    for index, credential in enumerate(credentials):
        if credential.label in successful_labels:
            credential_pool.mark_success(index)
    if args.retry_errors and not run_items:
        print("没有已有失败项需要重试。")
        print(json.dumps(common.write_reports(items, output_dir, args.model), ensure_ascii=False, indent=2))
        return 0

    streams_per_key = max(args.streams_per_key, 1)
    effective_concurrency = min(args.concurrency, max(len(credentials), 1) * streams_per_key)
    if effective_concurrency != args.concurrency:
        print(
            f"并发数   : 请求值 {args.concurrency}，实际 {effective_concurrency}；"
            f"Message 是实时流，每把 Key 最多 {streams_per_key} 路。"
        )
    else:
        print(f"并发数   : {effective_concurrency}（每把 Key 最多 {streams_per_key} 路实时流）")
    print(f"本次请求 : {len(run_items):,}（已成功跳过 {skipped_success:,}）")

    stop_event = threading.Event()
    started = time.monotonic()
    completed_now = successes_now = failed_now = stopped_now = 0
    credential_successes: Counter[str] = Counter()
    quota_stop = False
    with ThreadPoolExecutor(max_workers=effective_concurrency) as pool:
        futures: dict[Any, common.AudioItem] = {}
        next_index = 0

        def submit_until_full() -> None:
            nonlocal next_index
            while (
                not stop_event.is_set()
                and next_index < len(run_items)
                and len(futures) < effective_concurrency
            ):
                item = run_items[next_index]
                future = pool.submit(
                    process_one,
                    item,
                    items_dir=items_dir,
                    credential_pool=credential_pool,
                    key_offset=next_index,
                    args=args,
                    stop_event=stop_event,
                )
                futures[future] = item
                next_index += 1

        submit_until_full()
        while futures:
            done, _ = wait(set(futures), return_when=FIRST_COMPLETED)
            for future in done:
                item = futures.pop(future)
                try:
                    record = future.result()
                except Exception as exc:
                    record = {"status": "error", "error": str(exc)}
                status = record.get("status")
                if status == "stopped":
                    stopped_now += 1
                else:
                    completed_now += 1
                    if status == "success":
                        successes_now += 1
                        credential_successes[str(record.get("credential_label") or "unknown")] += 1
                    else:
                        failed_now += 1
                if record.get("credentials_exhausted"):
                    quota_stop = True
                    stop_event.set()
                elapsed = max(time.monotonic() - started, 1e-9)
                rate = completed_now / elapsed
                remaining = len(run_items) - completed_now - stopped_now
                eta = remaining / rate if rate and not stop_event.is_set() else 0.0
                ratio = completed_now / len(run_items) if run_items else 1.0
                filled = min(28, int(ratio * 28))
                bar = "█" * filled + "░" * (28 - filled)
                per_key = ",".join(
                    str(credential_successes.get(credential.label, 0))
                    for credential in credentials
                )
                with PRINT_LOCK:
                    print(
                        f"\r[{bar}] {completed_now:,}/{len(run_items):,} ({ratio:6.2%}) | "
                        f"成功 {successes_now:,} 失败 {failed_now:,} | {rate:.2f} 条/s | "
                        + ("额度耗尽，正在停止 " if stop_event.is_set() else f"ETA {eta / 60:.1f} 分钟 ")
                        + f"| K1..K{len(credentials)}成功 [{per_key}] | 最近 {item.uttid}",
                        end="",
                        flush=True,
                    )
            submit_until_full()
    if run_items:
        print()
    summary = common.write_reports(items, output_dir, args.model)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if quota_stop:
        print("全部可用 Key 的额度耗尽或鉴权失败，已停止；再次运行会跳过成功项。")
        return 3
    return 0 if summary["failed"] == 0 and summary["pending"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
