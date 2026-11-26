#!/usr/bin/env python3
"""Batch Tencent Cloud real-time ASR for reference_set_eval.jsonl."""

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


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "reference_set_eval.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "tencent_cloud_asr_eval"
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
    context: str = ""
    context_type: str = "scene"
    context_data: tuple[str, ...] = ()
    hotword_list: str = ""

    @property
    def has_context(self) -> bool:
        return bool(self.context_data or self.hotword_list)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def credentials_from_env() -> Credentials:
    secret_id = os.environ.get("TENCENT_SECRET_ID", "").strip()
    secret_key = os.environ.get("TENCENT_SECRET_KEY", "").strip()
    if not secret_id or not secret_key:
        raise ValueError("缺少 TENCENT_SECRET_ID 或 TENCENT_SECRET_KEY")
    return Credentials(secret_id=secret_id, secret_key=secret_key)


def reference_from_messages(row: dict[str, Any]) -> str:
    messages = row.get("messages") or []
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = str(message.get("content", ""))
        marker = "<asr_text>"
        return content.split(marker, 1)[1] if marker in content else content
    return ""


def discover_items(
    manifest_path: Path, dialects: list[str] | None = None
) -> list[AudioItem]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"输入清单不存在: {manifest_path}")
    selected = set(dialects or [])
    items: list[AudioItem] = []
    seen: set[tuple[str, str]] = set()
    with manifest_path.open(encoding="utf-8") as manifest:
        for line_number, line in enumerate(manifest, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                audios = row["audios"]
                if not isinstance(audios, list) or len(audios) != 1:
                    raise ValueError("audios 必须恰好包含一个路径")
                raw_path = Path(str(audios[0]))
                marker_index = raw_path.parts.index("reference_set")
                relative = Path(*raw_path.parts[marker_index + 1 :])
                dialect = relative.parts[0]
                audio_path = manifest_path.parent / "reference_set" / relative
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"清单格式错误 {manifest_path}:{line_number}: {exc}"
                ) from exc
            if selected and dialect not in selected:
                continue
            if not audio_path.is_file():
                raise FileNotFoundError(f"音频不存在: {audio_path}")
            key = audio_path.stem
            identity = (dialect, key)
            if identity in seen:
                raise ValueError(f"清单存在重复音频: {dialect}/{key}")
            seen.add(identity)
            items.append(
                AudioItem(
                    key=key,
                    dialect=dialect,
                    path=audio_path.resolve(),
                    reference=reference_from_messages(row),
                )
            )
    if selected:
        missing = sorted(selected - {item.dialect for item in items})
        if missing:
            raise ValueError(f"清单中没有这些方言: {', '.join(missing)}")
    return items


def discover_target_error_items(
    audio_dir: Path,
    metadata_path: Path,
    reference_field: str,
    context_field: str | None,
    context_type: str = "scene",
    hotword_weight: int = 10,
) -> list[AudioItem]:
    """Load target/error WAVs and optional structured context by shared key."""
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"音频目录不存在: {audio_dir}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"元数据不存在: {metadata_path}")

    metadata: dict[str, dict[str, Any]] = {}
    with metadata_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"元数据格式错误 {metadata_path}:{line_number}: {exc}"
                ) from exc
            key = str(row.get("key") or "").strip()
            if not key:
                raise ValueError(f"{metadata_path}:{line_number} 缺少 key")
            if key in metadata:
                raise ValueError(f"元数据存在重复 key: {key}")
            metadata[key] = row

    audio_files = sorted(audio_dir.rglob("*.wav"))
    if not audio_files:
        raise FileNotFoundError(f"音频目录没有 WAV: {audio_dir}")
    items: list[AudioItem] = []
    seen: set[str] = set()
    for audio_path in audio_files:
        key = audio_path.stem
        if key in seen:
            raise ValueError(f"音频目录存在重复 uttid: {key}")
        seen.add(key)
        if key not in metadata:
            raise ValueError(f"音频 {audio_path} 在元数据中没有对应 key")
        row = metadata[key]
        if reference_field not in row:
            raise ValueError(f"元数据 {key} 缺少参考字段 {reference_field}")
        context = ""
        context_data: tuple[str, ...] = ()
        hotword_list = ""
        if context_field:
            if context_field not in row:
                raise ValueError(f"元数据 {key} 缺少上下文字段 {context_field}")
            raw_context = row.get(context_field)
            if context_type == "dialogue_history":
                if not isinstance(raw_context, list):
                    raise ValueError(
                        f"元数据 {key} 的 {context_field} 必须是对话列表"
                    )
                turns: list[str] = []
                for turn in raw_context:
                    if isinstance(turn, dict):
                        role = str(turn.get("role") or "").strip()
                        text = str(
                            turn.get("text") or turn.get("content") or ""
                        ).strip()
                        if text:
                            turns.append(f"{role}：{text}" if role else text)
                    else:
                        text = str(turn or "").strip()
                        if text:
                            turns.append(text)
                context_data = tuple(turns)
                context = "\n".join(turns)
            elif context_type == "hotword":
                values = raw_context if isinstance(raw_context, list) else [raw_context]
                words = [str(value or "").strip() for value in values]
                words = [word for word in words if word][:128]
                hotword_list = ",".join(
                    f"{word}|{hotword_weight}" for word in words
                )
                context = "，".join(words)
            else:
                if isinstance(raw_context, list):
                    values = [str(value or "").strip() for value in raw_context]
                    context_data = tuple(value for value in values if value)
                    context = "\n".join(context_data)
                else:
                    context = str(raw_context or "").strip()
                    context_data = (context,) if context else ()
            if not context or not (context_data or hotword_list):
                raise ValueError(f"元数据 {key} 的 {context_field} 为空")
        items.append(
            AudioItem(
                key=key,
                dialect="items",
                path=audio_path.resolve(),
                reference=str(row.get(reference_field) or ""),
                context=context,
                context_type=context_type,
                context_data=context_data,
                hotword_list=hotword_list,
            )
        )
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


def build_context_message(
    context: str,
    context_type: str = "scene",
    context_data: tuple[str, ...] | None = None,
    hotword_list: str = "",
) -> dict[str, Any]:
    """Build the writeContent JSON contract documented by Tencent ASR V2."""
    text = context.strip()
    texts = tuple(value.strip() for value in (context_data or ()) if value.strip())
    if not texts and text and context_type != "hotword":
        texts = (text,)
    hotwords = hotword_list.strip()
    if not texts and not hotwords:
        raise ValueError("context 不能为空")
    message: dict[str, Any] = {"context_type": "context"}
    if hotwords:
        message["hotword_list"] = hotwords
    if texts:
        message["prompt"] = [
            {
                "context_type": context_type,
                "context_data": [{"text": value} for value in texts],
            }
        ]
    return message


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
    sample_rate, _, duration = audio_info(item.path)
    if sample_rate != 16000 and engine.startswith("16k_"):
        raise ValueError(
            f"{item.path} 是 {sample_rate}Hz，当前引擎 {engine} 需要 16kHz"
        )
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
        context_message = None
        if item.has_context:
            context_message = build_context_message(
                item.context,
                context_type=item.context_type,
                context_data=item.context_data,
                hotword_list=item.hotword_list,
            )
            ws.send(json.dumps(context_message, ensure_ascii=False))
        frames_per_chunk = max(1, round(sample_rate * chunk_ms / 1000))
        sent_frames = 0
        send_started = time.monotonic()
        with wave.open(str(item.path), "rb") as audio:
            while True:
                if stop_event.is_set():
                    raise TencentAsrError("任务已中断")
                chunk = audio.readframes(frames_per_chunk)
                if not chunk:
                    break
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
                break
        texts = stable if stable else latest
        prediction = "".join(texts[index] for index in sorted(texts)).strip()
        return {
            "prediction": prediction,
            "segments": [segments[index] for index in sorted(segments)],
            "voice_id": voice_id,
            "duration_seconds": round(duration, 3),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "response_count": len(responses),
            "context_injected": context_message is not None,
            "context_chars": len(item.context),
            "context_type": item.context_type if context_message else "",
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
        "context": item.context,
        "context_type": item.context_type if item.has_context else "",
        "context_data": list(item.context_data),
        "hotword_list": item.hotword_list,
        "context_injected": item.has_context,
        "context_chars": len(item.context),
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


def rebuild_indexes(output_root: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    if output_root.is_dir():
        for path in sorted(output_root.glob("*/*.json")):
            if path.name == "summary.json":
                continue
            record = load_record(path)
            if record and isinstance(record.get("key"), str):
                rows.append(record)
    dialects: dict[str, dict[str, int]] = {}
    totals = {"success": 0, "error": 0, "pending": 0}
    for row in rows:
        dialect = str(row.get("dialect", "unknown"))
        dialect_counts = dialects.setdefault(
            dialect, {"success": 0, "error": 0, "pending": 0}
        )
        status = str(row.get("status", "pending"))
        bucket = status if status in {"success", "error"} else "pending"
        totals[bucket] += 1
        dialect_counts[bucket] += 1
    summary = {
        **totals,
        "total": len(rows),
        "dialects": dialects,
        "updated_at": utc_now(),
    }
    atomic_write_json(output_root / "summary.json", summary)
    tsv_temp = output_root / f".uttid_text.tsv.tmp-{os.getpid()}"
    with tsv_temp.open("w", encoding="utf-8") as output:
        output.write("uttid\ttext\n")
        for row in sorted(rows, key=lambda value: str(value["key"])):
            key = str(row["key"]).replace("\t", " ").replace("\n", " ")
            text = str(row.get("prediction", "")).replace("\t", " ").replace("\n", " ")
            output.write(f"{key}\t{text}\n")
    os.replace(tsv_temp, output_root / "uttid_text.tsv")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--audio-dir",
        type=Path,
        help="target/error 模式：递归读取该目录的 WAV，按文件名关联元数据",
    )
    parser.add_argument(
        "--metadata-jsonl",
        type=Path,
        help="target/error 模式：含 key、参考文本和 context 的 JSONL",
    )
    parser.add_argument(
        "--reference-field",
        default="target_text",
        help="target/error 模式的参考文本字段（默认 target_text）",
    )
    parser.add_argument(
        "--context-field",
        help="target/error 模式中要通过 writeContent 注入的字段，例如 long_context",
    )
    parser.add_argument(
        "--context-type",
        choices=("scene", "domain", "dialogue_history", "hotword"),
        default="scene",
        help="writeContent 上下文类型；hotword 使用顶层 hotword_list",
    )
    parser.add_argument(
        "--hotword-weight",
        type=int,
        default=10,
        help="临时热词权重，允许 1-11 或 100，默认 10",
    )
    parser.add_argument("--dialect", action="append", dest="dialects")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--app-id", default=os.environ.get("TENCENT_APP_ID", "").strip()
    )
    parser.add_argument(
        "--engine",
        default=os.environ.get("TENCENT_ENGINE_MODEL_TYPE", DEFAULT_ENGINE),
    )
    parser.add_argument(
        "--concurrency",
        type=concurrency_value,
        default=concurrency_value(os.environ.get("TENCENT_CONCURRENCY", "20")),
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
    if bool(args.audio_dir) != bool(args.metadata_jsonl):
        raise ValueError("--audio-dir 和 --metadata-jsonl 必须同时提供")
    if args.context_field and not args.audio_dir:
        raise ValueError("--context-field 只能与 --audio-dir 一起使用")
    if args.hotword_weight not in {*range(1, 12), 100}:
        raise ValueError("--hotword-weight 必须是 1-11 或 100")


def main(argv: list[str] | None = None) -> int:
    load_env_file(SCRIPT_DIR / ".env")
    args = parse_args(argv)
    try:
        validate_args(args)
        credentials = credentials_from_env()
        if args.resolve_appid_only:
            app_id = args.app_id or resolve_app_id(credentials)
            print(f"TENCENT_APP_ID={app_id}")
            return 0
        input_path = args.input.resolve()
        output_root = args.output.resolve()
        if args.audio_dir:
            audio_dir = args.audio_dir.resolve()
            metadata_path = args.metadata_jsonl.resolve()
            items = discover_target_error_items(
                audio_dir,
                metadata_path,
                args.reference_field,
                args.context_field,
                args.context_type,
                args.hotword_weight,
            )
            input_description = (
                f"{audio_dir}（元数据: {metadata_path.name}，"
                f"context: {args.context_field or 'none'}，"
                f"type: {args.context_type if args.context_field else 'none'}）"
            )
        else:
            items = discover_items(input_path, args.dialects)
            input_description = str(input_path)
        if args.limit is not None:
            items = items[: args.limit]
        skipped_success, skipped_error, pending = classify_items(
            items, output_root, args.force, args.retry_errors
        )
        dialects = sorted({item.dialect for item in items})
        print(
            f"数据: {input_description}\n"
            f"输出: {output_root}\n"
            f"引擎: {args.engine}\n"
            f"方言: {', '.join(dialects)}\n"
            f"总计: {len(items)}，待处理: {len(pending)}，"
            f"跳过成功: {len(skipped_success)}，跳过失败: {len(skipped_error)}，"
            f"并发: {args.concurrency}，音频发送分片: {args.chunk_ms}ms"
        )
        if args.dry_run:
            print("dry-run 完成，未查询 APPID，也未调用 ASR。")
            return 0
        app_id = args.app_id or resolve_app_id(credentials)
        print(f"APPID: {app_id}")
        if not pending:
            summary = rebuild_indexes(output_root)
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
        summary = rebuild_indexes(output_root)
        if interrupted:
            return 130
        print(
            f"完成：累计成功 {summary['success']}，失败 {summary['error']}，"
            f"待处理 {summary['pending']}。"
        )
        print(f"汇总文件: {output_root / 'summary.json'}")
        print(f"两列表格: {output_root / 'uttid_text.tsv'}")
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
