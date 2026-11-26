#!/usr/bin/env python3
"""腾讯云实时语音识别（WebSocket V2）批量调用，默认引擎 Hy-ASR-3.0-preview（混元语音识别）。

用法：python tencent_cloud_asr.py --config config.json --input wav.scp --output-dir work --output hyp.txt --format text
      输入二选一：--input wav.list / wav.scp / 单个音频（无 uttid 时取文件名），或 --audio-dir <测试集>/wav（扫描目录）
配置（--config，JSON）：
  secret_id / secret_key   腾讯云 API 密钥
  app_id                   可选，留空时用密钥自动查询
  engine                   引擎：Hy-ASR-3.0-preview（混元，中英 + 20 种方言自动识别，只收 16k、≤60 秒）、
                           8k_zh_large（电话 8k 大模型）、16k_zh_dialect 等，见腾讯云文档 engine_model_type
采样率：Hy-ASR 与 16k_* 引擎需要 16k，8k 电话音频在内存中重采样到 16k 后发送（不改原文件，需要 numpy/scipy）；
        8k_* 引擎需要 8k 音频。按 200ms 分片 1:1 实时发送。
输出：--output 结果文件，--format text（每行 `uttid 文本`，直接给 computer_wer.py 打分）
      或 json（JSON Lines：uttid、wav、text），默认 <output-dir>/hyp.txt 或 hyp.jsonl；只含识别成功的条目。
      断点续跑：<output-dir>/<子目录>/<uttid>.json 每条一个，成功自动跳过，--retry-errors 重跑失败项；
      <output-dir>/summary.json 为成功/失败计数。
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import random
import sys
import threading
import time
import uuid
import wave
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import asr_io


WS_HOST = "asr.cloud.tencent.com"
WS_PATH_PREFIX = "/asr/v2"
CAM_HOST = "cam.tencentcloudapi.com"
CAM_ENDPOINT = f"https://{CAM_HOST}"
CAM_SERVICE = "cam"
CAM_ACTION = "GetUserAppId"
CAM_VERSION = "2019-01-16"
DEFAULT_ENGINE = "Hy-ASR-3.0-preview"
MAX_CONCURRENCY = 200


class TencentAsrError(RuntimeError):
    pass


class TencentApiError(TencentAsrError):
    BATCH_FATAL_CODES = {4000, 4001, 4002, 4003, 4004, 4005, 4010, 6001}
    NON_RETRYABLE_CODES = BATCH_FATAL_CODES | {4007, 4008}

    def __init__(self, code: int, message: str) -> None:
        self.code = code
        self.api_message = message
        self.batch_fatal = code in self.BATCH_FATAL_CODES
        self.retryable = code not in self.NON_RETRYABLE_CODES
        super().__init__(f"腾讯云错误 code={code}: {message}")


@dataclass(frozen=True)
class Credentials:
    secret_id: str
    secret_key: str


@dataclass(frozen=True)
class AudioItem:
    key: str
    dialect: str
    path: Path
    reference: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config(path: Path) -> dict[str, Any]:
    """读取 API 配置文件（JSON），以 _ 开头的字段是说明，忽略。"""
    if not path.is_file():
        raise ValueError(f"配置文件不存在: {path}")
    config = json.loads(path.read_text(encoding="utf-8"))
    return {key: value for key, value in config.items() if not key.startswith("_")}


def credentials_from_config(config: dict[str, Any]) -> Credentials:
    secret_id = str(config.get("secret_id", "")).strip()
    secret_key = str(config.get("secret_key", "")).strip()
    if not secret_id or not secret_key or secret_id.startswith("YOUR_") or secret_key.startswith("YOUR_"):
        raise ValueError("配置文件未填写 secret_id / secret_key（YOUR_ 开头为占位符）")
    return Credentials(secret_id=secret_id, secret_key=secret_key)


AUDIO_EXTENSIONS = {".wav", ".pcm", ".mp3", ".flac", ".ogg", ".m4a"}


def discover_items_from_dir(
    audio_dir: Path, dialects: list[str] | None = None
) -> list[AudioItem]:
    """从音频目录扫描音频文件，子目录名作为方言名，无子目录则方言为 'default'。"""
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"音频目录不存在: {audio_dir}")
    audio_dir = audio_dir.resolve()
    selected = set(dialects or [])
    items: list[AudioItem] = []
    seen: set[tuple[str, str]] = set()
    # 先收集直接子目录下的音频（子目录名作为方言）
    subdirs = sorted(d for d in audio_dir.iterdir() if d.is_dir())
    has_subdirs = any(
        any(f.suffix.lower() in AUDIO_EXTENSIONS for f in sd.iterdir())
        for sd in subdirs
    )
    if has_subdirs:
        for subdir in subdirs:
            dialect = subdir.name
            if selected and dialect not in selected:
                continue
            for path in sorted(subdir.iterdir()):
                if path.suffix.lower() not in AUDIO_EXTENSIONS:
                    continue
                key = path.stem
                identity = (dialect, key)
                if identity in seen:
                    raise ValueError(f"存在重复音频: {dialect}/{key}")
                seen.add(identity)
                items.append(
                    AudioItem(key=key, dialect=dialect, path=path, reference="")
                )
    else:
        # 目录下直接就是音频文件，方言统一为 default
        dialect = "default"
        if not selected or dialect in selected:
            for path in sorted(audio_dir.iterdir()):
                if path.suffix.lower() not in AUDIO_EXTENSIONS:
                    continue
                key = path.stem
                identity = (dialect, key)
                if identity in seen:
                    raise ValueError(f"存在重复音频: {dialect}/{key}")
                seen.add(identity)
                items.append(
                    AudioItem(key=key, dialect=dialect, path=path, reference="")
                )
    if selected:
        missing = sorted(selected - {item.dialect for item in items})
        if missing:
            raise ValueError(f"目录中没有这些方言: {', '.join(missing)}")
    if not items:
        raise ValueError(f"目录中未找到音频文件: {audio_dir}")
    return items


def tc3_sign(
    credentials: Credentials,
    host: str,
    service: str,
    action: str,
    version: str,
    payload: bytes,
    timestamp: int,
) -> dict[str, str]:
    content_type = "application/json; charset=utf-8"
    date = datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%d")
    canonical_headers = f"content-type:{content_type}\nhost:{host}\n"
    signed_headers = "content-type;host"
    canonical_request = "\n".join(
        [
            "POST",
            "/",
            "",
            canonical_headers,
            signed_headers,
            hashlib.sha256(payload).hexdigest(),
        ]
    )
    credential_scope = f"{date}/{service}/tc3_request"
    string_to_sign = "\n".join(
        [
            "TC3-HMAC-SHA256",
            str(timestamp),
            credential_scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )

    def sign(key: bytes, message: str) -> bytes:
        return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()

    secret_date = sign(("TC3" + credentials.secret_key).encode("utf-8"), date)
    secret_service = sign(secret_date, service)
    secret_signing = sign(secret_service, "tc3_request")
    signature = hmac.new(
        secret_signing, string_to_sign.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    authorization = (
        "TC3-HMAC-SHA256 "
        f"Credential={credentials.secret_id}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )
    return {
        "Authorization": authorization,
        "Content-Type": content_type,
        "Host": host,
        "X-TC-Action": action,
        "X-TC-Timestamp": str(timestamp),
        "X-TC-Version": version,
    }


def resolve_app_id(credentials: Credentials, timeout: float = 20.0) -> str:
    payload = b"{}"
    timestamp = int(time.time())
    headers = tc3_sign(
        credentials,
        CAM_HOST,
        CAM_SERVICE,
        CAM_ACTION,
        CAM_VERSION,
        payload,
        timestamp,
    )
    request = Request(CAM_ENDPOINT, data=payload, headers=headers, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise TencentAsrError(f"自动获取 APPID 失败: HTTP {exc.code}: {detail}") from exc
    except (URLError, OSError, json.JSONDecodeError) as exc:
        raise TencentAsrError(f"自动获取 APPID 失败: {exc}") from exc
    result = body.get("Response") or {}
    if "Error" in result:
        error = result["Error"] or {}
        raise TencentAsrError(
            "自动获取 APPID 失败: "
            f"{error.get('Code', 'unknown')}: {error.get('Message', '')}"
        )
    app_id = str(result.get("AppId", "")).strip()
    if not app_id:
        raise TencentAsrError("GetUserAppId 未返回 AppId")
    return app_id


def build_ws_url(
    credentials: Credentials,
    app_id: str,
    engine: str,
    voice_id: str,
    timestamp: int | None = None,
    nonce: int | None = None,
) -> str:
    now = int(time.time()) if timestamp is None else timestamp
    random_nonce = random.randint(1, 2_147_483_647) if nonce is None else nonce
    params: dict[str, str | int] = {
        "engine_model_type": engine,
        "expired": now + 3600,
        "filter_dirty": 0,
        "filter_empty_result": 1,
        "filter_modal": 0,
        "filter_punc": 0,
        "needvad": 1,
        "nonce": random_nonce,
        "secretid": credentials.secret_id,
        "timestamp": now,
        "voice_format": 1,
        "voice_id": voice_id,
    }
    query = urlencode(sorted(params.items()))
    signature_source = f"{WS_HOST}{WS_PATH_PREFIX}/{app_id}?{query}"
    signature = base64.b64encode(
        hmac.new(
            credentials.secret_key.encode("utf-8"),
            signature_source.encode("utf-8"),
            hashlib.sha1,
        ).digest()
    ).decode("ascii")
    return (
        f"wss://{WS_HOST}{WS_PATH_PREFIX}/{app_id}?{query}"
        f"&signature={quote(signature, safe='')}"
    )


def audio_info(path: Path) -> tuple[int, int, float]:
    try:
        with wave.open(str(path), "rb") as audio:
            channels = audio.getnchannels()
            sample_width = audio.getsampwidth()
            sample_rate = audio.getframerate()
            frame_count = audio.getnframes()
            compression = audio.getcomptype()
    except (wave.Error, OSError) as exc:
        raise ValueError(f"WAV 读取失败 {path}: {exc}") from exc
    if channels != 1 or sample_width != 2 or sample_rate not in {8000, 16000}:
        raise ValueError(
            f"音频格式不支持 {path}: channels={channels}, "
            f"sample_width={sample_width}, sample_rate={sample_rate}"
        )
    if compression != "NONE":
        raise ValueError(f"音频必须为未压缩 PCM WAV: {path}")
    duration = frame_count / sample_rate if sample_rate else 0.0
    return sample_rate, frame_count, duration


def engine_sample_rate(engine: str) -> int:
    """8k_* 引擎收 8k，其余（Hy-ASR、16k_*）收 16k。"""
    return 8000 if engine.startswith("8k_") else 16000


def load_pcm(path: Path, target_rate: int) -> bytes:
    """读取 16bit 单声道 PCM；采样率与引擎不符时在内存中重采样（不改原文件）。"""
    with wave.open(str(path), "rb") as audio:
        sample_rate = audio.getframerate()
        pcm = audio.readframes(audio.getnframes())
    if sample_rate == target_rate:
        return pcm
    try:
        import numpy as np
        from scipy.signal import resample_poly
    except ImportError as exc:
        raise RuntimeError("8k/16k 重采样需要 numpy 和 scipy：pip install numpy scipy") from exc
    from math import gcd

    factor = gcd(sample_rate, target_rate)
    samples = np.frombuffer(pcm, dtype="<i2").astype("float32")
    resampled = resample_poly(samples, target_rate // factor, sample_rate // factor)
    return np.clip(resampled, -32768, 32767).astype("<i2").tobytes()


def require_websocket_client():
    try:
        import websocket
    except ImportError as exc:
        raise RuntimeError(
            "缺少 websocket-client，请先运行 ./setup.sh"
        ) from exc
    return websocket


def parse_ws_message(raw: str | bytes) -> dict[str, Any]:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TencentAsrError(f"腾讯云返回了无效 JSON: {raw[:200]}") from exc
    if not isinstance(value, dict):
        raise TencentAsrError("腾讯云返回内容不是 JSON 对象")
    code = int(value.get("code", 0))
    if code != 0:
        raise TencentApiError(code, str(value.get("message", "")))
    return value


def transcribe_once(
    item: AudioItem,
    credentials: Credentials,
    app_id: str,
    engine: str,
    chunk_ms: int,
    connect_timeout: float,
    response_timeout: float,
    stop_event: threading.Event,
) -> dict[str, Any]:
    websocket = require_websocket_client()
    _, _, duration = audio_info(item.path)
    sample_rate = engine_sample_rate(engine)
    pcm = load_pcm(item.path, sample_rate)
    voice_id = str(uuid.uuid4())
    url = build_ws_url(credentials, app_id, engine, voice_id)
    ws = None
    started = time.monotonic()
    responses: list[dict[str, Any]] = []
    try:
        ws = websocket.create_connection(url, timeout=connect_timeout)
        handshake = parse_ws_message(ws.recv())
        responses.append(handshake)
        ws.settimeout(response_timeout)
        chunk_bytes = max(1, round(sample_rate * chunk_ms / 1000)) * 2
        sent_frames = 0
        send_started = time.monotonic()
        for offset in range(0, len(pcm), chunk_bytes):
            if stop_event.is_set():
                raise TencentAsrError("任务已中断")
            chunk = pcm[offset:offset + chunk_bytes]
            ws.send_binary(chunk)
            sent_frames += len(chunk) // 2
            target = send_started + sent_frames / sample_rate
            remaining = target - time.monotonic()
            if remaining > 0 and stop_event.wait(remaining):
                raise TencentAsrError("任务已中断")
        ws.send(json.dumps({"type": "end"}, ensure_ascii=False))

        stable: dict[int, str] = {}
        latest: dict[int, str] = {}
        segments: dict[int, dict[str, Any]] = {}
        got_final = False
        try:
            while True:
                message = parse_ws_message(ws.recv())
                responses.append(message)
                result = message.get("result")
                if isinstance(result, dict):
                    index = int(result.get("index", len(latest)))
                    text = str(result.get("voice_text_str", ""))
                    latest[index] = text
                    if int(result.get("slice_type", -1)) == 2:
                        stable[index] = text
                        segments[index] = {
                            "index": index,
                            "start_time": result.get("start_time"),
                            "end_time": result.get("end_time"),
                            "text": text,
                        }
                if int(message.get("final", 0)) == 1:
                    got_final = True
                    break
        except TencentAsrError as exc:
            if not latest:
                raise
            # 服务端提前关闭连接但已有结果，用已有结果作为最终输出
            got_final = False
        texts = stable if stable else latest
        prediction = "".join(texts[index] for index in sorted(texts)).strip()
        if not prediction and not got_final:
            raise TencentAsrError("连接关闭且未获得有效识别结果")
        return {
            "prediction": prediction,
            "segments": [segments[index] for index in sorted(segments)],
            "voice_id": voice_id,
            "duration_seconds": round(duration, 3),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "response_count": len(responses),
            "result_complete": got_final,
        }
    finally:
        if ws is not None:
            try:
                ws.close()
            except BaseException:
                pass


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}"
    )
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_record(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def record_path(output_root: Path, item: AudioItem) -> Path:
    return output_root / item.dialect / f"{item.key}.json"


def base_record(
    item: AudioItem, app_id: str, engine: str, credential_fingerprint: str
) -> dict[str, Any]:
    return {
        "status": "processing",
        "key": item.key,
        "dialect": item.dialect,
        "audio_path": str(item.path),
        "reference": item.reference,
        "app_id": app_id,
        "engine_model_type": engine,
        "credential_fingerprint": credential_fingerprint,
        "created_at": utc_now(),
        "updated_at": utc_now(),
    }


def process_item(
    item: AudioItem,
    credentials: Credentials,
    app_id: str,
    engine: str,
    output_root: Path,
    chunk_ms: int,
    connect_timeout: float,
    response_timeout: float,
    retries: int,
    stop_event: threading.Event,
) -> dict[str, Any]:
    fingerprint = hashlib.sha256(credentials.secret_id.encode("utf-8")).hexdigest()[:12]
    record = base_record(item, app_id, engine, fingerprint)
    path = record_path(output_root, item)
    atomic_write_json(path, record)
    last_error: BaseException | None = None
    for attempt in range(1, retries + 2):
        if stop_event.is_set():
            break
        try:
            result = transcribe_once(
                item,
                credentials,
                app_id,
                engine,
                chunk_ms,
                connect_timeout,
                response_timeout,
                stop_event,
            )
            record.update(
                {
                    "status": "success",
                    **result,
                    "attempts": attempt,
                    "updated_at": utc_now(),
                }
            )
            atomic_write_json(path, record)
            return record
        except BaseException as exc:
            last_error = exc
            if isinstance(exc, TencentApiError):
                if exc.batch_fatal:
                    stop_event.set()
                if not exc.retryable:
                    break
            if attempt <= retries and not stop_event.is_set():
                time.sleep(min(2 ** (attempt - 1), 8))
    message = str(last_error) if last_error is not None else "任务已中断"
    record.update(
        {
            "status": "error",
            "error_type": type(last_error).__name__ if last_error else "Interrupted",
            "error": message,
            "error_code": last_error.code
            if isinstance(last_error, TencentApiError)
            else None,
            "batch_fatal": bool(
                isinstance(last_error, TencentApiError) and last_error.batch_fatal
            ),
            "attempts": attempt if "attempt" in locals() else 0,
            "updated_at": utc_now(),
        }
    )
    atomic_write_json(path, record)
    return record


def classify_items(
    items: list[AudioItem],
    output_root: Path,
    force: bool,
    retry_errors: bool,
) -> tuple[list[AudioItem], list[AudioItem], list[AudioItem]]:
    successes: list[AudioItem] = []
    errors: list[AudioItem] = []
    pending: list[AudioItem] = []
    for item in items:
        record = None if force else load_record(record_path(output_root, item))
        if record and record.get("status") == "success":
            successes.append(item)
        elif record and record.get("status") == "error" and not retry_errors:
            errors.append(item)
        else:
            pending.append(item)
    return successes, errors, pending


def rebuild_indexes(
    output_root: Path, items: list[AudioItem], export_path: Path, fmt: str
) -> dict[str, Any]:
    """按本次输入的条目汇总 summary.json，并导出结果文件（只含识别成功的条目，失败的按缺失计入 CER）。"""
    dialects: dict[str, dict[str, int]] = {}
    totals = {"success": 0, "error": 0, "pending": 0}
    with asr_io.ResultWriter(export_path, fmt, overwrite=True) as writer:
        for item in items:
            record = load_record(record_path(output_root, item)) or {}
            status = str(record.get("status", "pending"))
            bucket = status if status in {"success", "error"} else "pending"
            totals[bucket] += 1
            dialects.setdefault(item.dialect, {"success": 0, "error": 0, "pending": 0})[bucket] += 1
            if bucket == "success":
                writer.write(item.key, item.path, str(record.get("prediction", "")))
    summary = {
        **totals,
        "total": len(items),
        "dialects": dialects,
        "updated_at": utc_now(),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_root / "summary.json", summary)
    return summary


def format_duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class Progress:
    def __init__(self, total: int, skipped_success: int, skipped_error: int) -> None:
        self.total = total
        self.done = skipped_success + skipped_error
        self.skipped_success = skipped_success
        self.skipped_error = skipped_error
        self.success = 0
        self.error = 0
        self.started = time.monotonic()
        self.lock = threading.Lock()
        self.print_every = max(1, total // 200)

    def update(self, item: AudioItem, record: dict[str, Any]) -> None:
        with self.lock:
            self.done += 1
            status = str(record.get("status", "error"))
            if status == "success":
                self.success += 1
            else:
                self.error += 1
            processed = self.success + self.error
            elapsed = max(time.monotonic() - self.started, 0.001)
            rate = processed / elapsed
            remaining = max(0, self.total - self.done)
            eta = remaining / rate if rate else 0.0
            if (
                self.done == self.total
                or self.done % self.print_every == 0
                or status != "success"
            ):
                percent = self.done / self.total * 100 if self.total else 100.0
                print(
                    f"进度 {self.done}/{self.total} ({percent:6.2f}%) | "
                    f"本次成功 {self.success} 失败 {self.error} | "
                    f"跳过成功 {self.skipped_success} 跳过失败 {self.skipped_error} | "
                    f"ETA {format_duration(eta)} | {item.dialect}/{item.key}",
                    flush=True,
                )


def concurrency_value(raw: str) -> int:
    value = int(raw)
    if not 1 <= value <= MAX_CONCURRENCY:
        raise argparse.ArgumentTypeError(f"并发必须在 1 到 {MAX_CONCURRENCY} 之间")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="API 配置文件（JSON），见同目录 config.json")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="wav.list / wav.scp / 单个音频路径")
    source.add_argument("--audio-dir", type=Path, help="音频目录：扫描目录下音频，子目录名作为测试集名")
    parser.add_argument("--output-dir", type=Path, default=Path("results"),
                        help="每条结果一个 JSON（断点续跑用）及 summary.json")
    parser.add_argument("--output", type=Path, default=None,
                        help="识别结果文件，默认 <output-dir>/hyp.txt（text）或 hyp.jsonl（json）")
    parser.add_argument("--format", choices=asr_io.FORMATS, default="text",
                        help="text：每行 `uttid 结果`；json：每行一个 JSON 对象")
    parser.add_argument("--dialect", action="append", dest="dialects")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--app-id", default="", help="覆盖配置文件中的 app_id")
    parser.add_argument("--engine", default="", help="覆盖配置文件中的 engine")
    parser.add_argument(
        "--concurrency",
        type=concurrency_value,
        default=20,
    )
    parser.add_argument("--chunk-ms", type=int, default=200)
    parser.add_argument("--connect-timeout", type=float, default=20.0)
    parser.add_argument("--response-timeout", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resolve-appid-only", action="store_true")
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit 必须大于 0")
    if not 40 <= args.chunk_ms <= 1000:
        raise ValueError("--chunk-ms 必须在 40 到 1000 之间")
    if args.connect_timeout <= 0 or args.response_timeout <= 0:
        raise ValueError("超时必须大于 0")
    if args.retries < 0:
        raise ValueError("--retries 不能小于 0")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        validate_args(args)
        config = load_config(args.config)
        args.app_id = args.app_id or str(config.get("app_id", "")).strip()
        if args.app_id.startswith("YOUR_"):
            args.app_id = ""
        args.engine = args.engine or str(config.get("engine", "")).strip() or DEFAULT_ENGINE
        if args.resolve_appid_only:
            credentials = credentials_from_config(config)
            app_id = args.app_id or resolve_app_id(credentials)
            print(f"TENCENT_APP_ID={app_id}")
            return 0
        output_root = args.output_dir.resolve()
        default_name = "hyp.jsonl" if args.format == "json" else "hyp.txt"
        export_path = (args.output or output_root / default_name).resolve()
        if args.audio_dir is not None:
            items = discover_items_from_dir(args.audio_dir.resolve(), args.dialects)
        else:
            items = [AudioItem(key=uttid, dialect="default", path=path, reference="")
                     for uttid, path in asr_io.read_input(args.input.resolve())]
        if args.limit is not None:
            items = items[: args.limit]
        skipped_success, skipped_error, pending = classify_items(
            items, output_root, args.force, args.retry_errors
        )
        dialects = sorted({item.dialect for item in items})
        input_desc = f"音频目录: {args.audio_dir}" if args.audio_dir else f"输入: {args.input}"
        print(
            f"{input_desc}\n"
            f"结果: {export_path}（{args.format}）\n"
            f"中间结果: {output_root}\n"
            f"引擎: {args.engine}\n"
            f"方言: {', '.join(dialects)}\n"
            f"总计: {len(items)}，待处理: {len(pending)}，"
            f"跳过成功: {len(skipped_success)}，跳过失败: {len(skipped_error)}，"
            f"并发: {args.concurrency}，音频发送分片: {args.chunk_ms}ms"
        )
        if args.dry_run:
            print("dry-run 完成，未查询 APPID，也未调用 ASR。")
            return 0
        credentials = credentials_from_config(config)
        app_id = args.app_id or resolve_app_id(credentials)
        print(f"APPID: {app_id}")
        if not pending:
            summary = rebuild_indexes(output_root, items, export_path, args.format)
            print(
                f"没有待处理任务。累计成功 {summary['success']}，"
                f"失败 {summary['error']}。"
            )
            return 0
        require_websocket_client()
        stop_event = threading.Event()
        progress = Progress(len(items), len(skipped_success), len(skipped_error))
        executor = ThreadPoolExecutor(
            max_workers=args.concurrency, thread_name_prefix="tencent-asr"
        )
        pending_iterator = iter(pending)
        futures: dict[Future[dict[str, Any]], AudioItem] = {}

        def submit_next() -> bool:
            if stop_event.is_set():
                return False
            try:
                item = next(pending_iterator)
            except StopIteration:
                return False
            future = executor.submit(
                process_item,
                item,
                credentials,
                app_id,
                args.engine,
                output_root,
                args.chunk_ms,
                args.connect_timeout,
                args.response_timeout,
                args.retries,
                stop_event,
            )
            futures[future] = item
            return True

        for _ in range(min(args.concurrency, len(pending))):
            submit_next()
        interrupted = False
        try:
            while futures:
                future = next(as_completed(futures))
                item = futures.pop(future)
                try:
                    record = future.result()
                except BaseException as exc:
                    fingerprint = hashlib.sha256(
                        credentials.secret_id.encode("utf-8")
                    ).hexdigest()[:12]
                    record = base_record(item, app_id, args.engine, fingerprint)
                    record.update(
                        {
                            "status": "error",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "updated_at": utc_now(),
                        }
                    )
                    atomic_write_json(record_path(output_root, item), record)
                progress.update(item, record)
                submit_next()
        except KeyboardInterrupt:
            interrupted = True
            stop_event.set()
            print("收到中断；已完成结果已保存，可断点续跑。", file=sys.stderr)
            for future in futures:
                future.cancel()
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
        summary = rebuild_indexes(output_root, items, export_path, args.format)
        if interrupted:
            return 130
        print(
            f"完成：累计成功 {summary['success']}，失败 {summary['error']}，"
            f"待处理 {summary['pending']}。"
        )
        print(f"识别结果: {export_path}")
        print(f"汇总计数: {output_root / 'summary.json'}")
        if stop_event.is_set() and any(
            record.get("batch_fatal")
            for record in (
                load_record(record_path(output_root, item)) or {} for item in pending
            )
        ):
            print("检测到账号级致命错误，已停止继续提交剩余任务。", file=sys.stderr)
            return 3
        return 1 if progress.error else 0
    except (ValueError, FileNotFoundError, RuntimeError, TencentAsrError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

