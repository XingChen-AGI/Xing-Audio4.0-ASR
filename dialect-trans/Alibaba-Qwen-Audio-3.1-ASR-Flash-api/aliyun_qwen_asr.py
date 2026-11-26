#!/usr/bin/env python3
"""Batch-evaluate Aliyun Qwen-Audio-3.1-ASR-Flash with local WAV Base64 input."""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import json
import os
import random
import re
import sys
import threading
import time
import unicodedata
import wave

import asr_io
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = Path(".")
DEFAULT_OUTPUT_DIR = Path("results")
DEFAULT_MODEL = "qwen-audio-3.1-asr-flash"
ENDPOINT_TEMPLATE = (
    "https://{workspace_id}.cn-beijing.maas.aliyuncs.com/api/v1/services/"
    "aigc/multimodal-generation/generation"
)
BASE64_REQUEST_LIMIT = 10 * 1024 * 1024
RETRYABLE_HTTP_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
PRINT_LOCK = threading.Lock()
# --input 给出 wav.list / wav.scp / 单个音频时，discover_items 改为读它；--output/--format 导出识别结果。
INPUT_LIST: Path | None = None
EXPORT: dict[str, Any] = {"output": None, "format": "text"}


@dataclass(frozen=True)
class AudioItem:
    uttid: str
    audio_path: Path
    reference: str
    duration: float
    sample_rate: int
    context: str = ""


class ApiCallError(RuntimeError):
    def __init__(
        self,
        message: str,
        retryable: bool = False,
        quota_exhausted: bool = False,
        credential_unusable: bool = False,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.quota_exhausted = quota_exhausted
        self.credential_unusable = credential_unusable


@dataclass(frozen=True)
class ApiCredential:
    label: str
    endpoint: str
    api_key: str


class CredentialPool:
    def __init__(self, credentials: list[ApiCredential]) -> None:
        if not credentials:
            raise ValueError("没有可用 API 凭据")
        self.credentials = credentials
        self._disabled: dict[int, str] = {}
        self._succeeded: set[int] = set()
        self._lock = threading.Lock()

    @property
    def total(self) -> int:
        return len(self.credentials)

    def active_count(self) -> int:
        with self._lock:
            return len(self.credentials) - len(self._disabled)

    def acquire(self, offset: int, exclude: set[int]) -> tuple[int, ApiCredential] | None:
        with self._lock:
            total = len(self.credentials)
            for step in range(total):
                index = (offset + step) % total
                if index not in self._disabled and index not in exclude:
                    return index, self.credentials[index]
            for step in range(total):
                index = (offset + step) % total
                if index not in self._disabled:
                    return index, self.credentials[index]
        return None

    def disable(self, index: int, reason: str) -> bool:
        with self._lock:
            self._disabled[index] = reason
            return len(self._disabled) == len(self.credentials)

    def mark_success(self, index: int) -> None:
        with self._lock:
            self._succeeded.add(index)

    def has_succeeded(self, index: int) -> bool:
        with self._lock:
            return index in self._succeeded

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total": len(self.credentials),
                "active": len(self.credentials) - len(self._disabled),
                "disabled": {
                    self.credentials[index].label: reason
                    for index, reason in sorted(self._disabled.items())
                },
            }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"").strip("'"))


def read_wav_info(path: Path) -> tuple[float, int]:
    try:
        with wave.open(str(path), "rb") as wav:
            if wav.getcomptype() != "NONE":
                raise ValueError(f"不是未压缩 PCM WAV: {path}")
            if wav.getnchannels() != 1:
                raise ValueError(f"不是单声道 WAV: {path}")
            if wav.getsampwidth() != 2:
                raise ValueError(f"不是 16-bit WAV: {path}")
            rate = wav.getframerate()
            duration = wav.getnframes() / rate
            return duration, rate
    except wave.Error as exc:
        raise ValueError(f"WAV 文件损坏或格式不兼容: {path}: {exc}") from exc


def read_references(text_path: Path | None) -> dict[str, str]:
    if text_path is None:
        return {}
    if not text_path.is_file():
        raise FileNotFoundError(f"参考文本不存在: {text_path}")
    references: dict[str, str] = {}
    for line_no, raw in enumerate(text_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        fields = line.split(maxsplit=1)
        uttid = fields[0]
        reference = fields[1] if len(fields) == 2 else ""
        if uttid in references:
            raise ValueError(f"参考文本存在重复 uttid: {text_path}:{line_no}: {uttid}")
        references[uttid] = reference
    return references


def read_jsonl_metadata(path: Path | None, key_field: str) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"JSONL 元数据不存在: {path}")
    records: dict[str, dict[str, Any]] = {}
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSONL 格式错误: {path}:{line_no}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"JSONL 每行必须是对象: {path}:{line_no}")
        key = str(record.get(key_field) or "").strip()
        if not key:
            raise ValueError(f"JSONL 缺少键字段 {key_field!r}: {path}:{line_no}")
        if key in records:
            raise ValueError(f"JSONL 存在重复键 {key!r}: {path}:{line_no}")
        records[key] = record
    return records


def discover_items(
    data_dir: Path,
    audio_dir: Path | None = None,
    reference_file: Path | None = None,
    metadata_jsonl: Path | None = None,
    metadata_key_field: str = "key",
    reference_field: str | None = None,
    context_field: str | None = None,
    only_with_reference: bool = False,
) -> list[AudioItem]:
    if INPUT_LIST is not None:
        return items_from_input(INPUT_LIST, reference_file)
    wav_dir = audio_dir or data_dir / "wav"
    text_path = reference_file if reference_file is not None else data_dir / "text"
    if not wav_dir.is_dir():
        raise FileNotFoundError(f"音频目录不存在: {wav_dir}")
    if reference_file is None and not text_path.is_file():
        text_path = None
    references = read_references(text_path)
    metadata = read_jsonl_metadata(metadata_jsonl, metadata_key_field)
    audio_paths = sorted(wav_dir.rglob("*.wav"))
    if not audio_paths:
        raise ValueError(f"音频目录下没有 WAV: {wav_dir}")
    by_stem: dict[str, Path] = {}
    for audio_path in audio_paths:
        if audio_path.stem in by_stem:
            raise ValueError(
                f"音频 uttid（文件名 stem）重复: {audio_path.stem}: "
                f"{by_stem[audio_path.stem]} / {audio_path}"
            )
        by_stem[audio_path.stem] = audio_path

    # Audio is authoritative: decode every WAV in the selected directory, even
    # if a few files have no reference transcription.
    items: list[AudioItem] = []
    for uttid, audio_path in sorted(by_stem.items()):
        metadata_record = metadata.get(uttid, {})
        reference = (
            str(metadata_record.get(reference_field) or "")
            if reference_field
            else references.get(uttid, "")
        )
        context = (
            str(metadata_record.get(context_field) or "") if context_field else ""
        )
        if only_with_reference and not reference.strip():
            continue
        duration, sample_rate = read_wav_info(audio_path)
        items.append(
            AudioItem(
                uttid=uttid,
                audio_path=audio_path.resolve(),
                reference=reference,
                duration=duration,
                sample_rate=sample_rate,
                context=context,
            )
        )
    if not items:
        raise ValueError(
            f"没有可处理音频：audio={wav_dir}, reference={text_path}, "
            f"only_with_reference={only_with_reference}"
        )
    return items


def items_from_input(input_path: Path, reference_file: Path | None) -> list[AudioItem]:
    """wav.list（uttid 取文件名）/ wav.scp / 单个音频 -> AudioItem 列表。"""
    references = read_references(reference_file) if reference_file is not None and reference_file.is_file() else {}
    items = []
    for uttid, audio_path in asr_io.read_input(input_path):
        duration, sample_rate = read_wav_info(audio_path)
        items.append(AudioItem(uttid=uttid, audio_path=audio_path, reference=references.get(uttid, ""),
                               duration=duration, sample_rate=sample_rate))
    return items


def configure_io(args: argparse.Namespace) -> None:
    global INPUT_LIST
    INPUT_LIST = Path(args.input).expanduser() if args.input else None
    EXPORT.update(output=args.output, format=args.format)


def export_results(items: list[AudioItem], output_dir: Path) -> Path:
    """按输入顺序把成功的识别结果写成 text（uttid 结果）或 json（每行一个 JSON）。"""
    fmt = EXPORT["format"]
    output = Path(EXPORT["output"]) if EXPORT["output"] else output_dir / ("hyp.jsonl" if fmt == "json" else "hyp.txt")
    with asr_io.ResultWriter(output, fmt, overwrite=True) as writer:
        for item in items:
            record = read_result(result_path(output_dir / "items", item.uttid))
            if record and record.get("status") == "success":
                writer.write(item.uttid, item.audio_path, str(record.get("hypothesis") or ""))
    return output


def normalize_zh(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    # 中文 CER：保留汉字、字母和数字，移除空白与标点。
    return "".join(ch for ch in text if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")


def levenshtein_counts(reference: str, hypothesis: str) -> tuple[int, int, int]:
    """Return substitution, deletion and insertion counts."""
    n, m = len(reference), len(hypothesis)
    dp: list[list[tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)
    ]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                continue
            _, ss, sd, si = dp[i - 1][j - 1]
            sub = (ss + sd + si + 1, ss + 1, sd, si)
            _, ds, dd, di = dp[i - 1][j]
            delete = (ds + dd + di + 1, ds, dd + 1, di)
            _, ins_s, ins_d, ins_i = dp[i][j - 1]
            insert = (ins_s + ins_d + ins_i + 1, ins_s, ins_d, ins_i + 1)
            dp[i][j] = min(sub, delete, insert, key=lambda x: x[0])
    _, substitutions, deletions, insertions = dp[n][m]
    return substitutions, deletions, insertions


def safe_error_text(value: Any, limit: int = 1200) -> str:
    text = str(value).replace("\n", " ").replace("\r", " ")
    return text[:limit]


def is_quota_exhausted(code: Any, message: Any) -> bool:
    """Detect terminal account/free-quota exhaustion, not temporary rate limits."""
    value = f"{code} {message}".lower()
    markers = (
        "arrearage",
        "insufficientbalance",
        "freequotaexhausted",
        "quotaexhausted",
        "free_tier_exhausted",
        "freetieronly",
        "quota exhausted",
        "free quota has been exhausted",
        "free tier quota has been exhausted",
        "insufficient balance",
        "account is in arrears",
        "免费额度已用完",
        "免费额度耗尽",
        "额度已用完",
        "额度已耗尽",
        "余额不足",
        "账户欠费",
        "账号欠费",
    )
    return any(marker in value for marker in markers)


def collect_api_keys(command_line_key: str) -> tuple[str, ...]:
    candidates: list[str] = []
    if command_line_key.strip():
        candidates.append(command_line_key.strip())
    single = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if single:
        candidates.append(single)
    multiple = os.getenv("DASHSCOPE_API_KEYS", "")
    candidates.extend(part.strip() for part in re.split(r"[,;\n]", multiple))
    # Preserve order while removing blanks and accidental duplicates.
    return tuple(dict.fromkeys(key for key in candidates if key))


def endpoint_from_base_url(base_url: str) -> str:
    value = base_url.strip().rstrip("/")
    if value.endswith("/services/aigc/multimodal-generation/generation"):
        return value
    if not value.endswith("/api/v1"):
        raise ValueError(f"账号 base_url 必须以 /api/v1 结尾：{value}")
    return value + "/services/aigc/multimodal-generation/generation"


def load_account_credentials(path: Path) -> list[ApiCredential]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    accounts = payload.get("accounts") if isinstance(payload, dict) else payload
    if not isinstance(accounts, list):
        raise ValueError(f"账号文件必须是列表或包含 accounts 列表：{path}")
    credentials: list[ApiCredential] = []
    for account_index, account in enumerate(accounts, 1):
        if not isinstance(account, dict):
            raise ValueError(f"账号配置格式错误：accounts[{account_index - 1}]")
        name = str(account.get("name") or f"account_{account_index}")
        endpoint = endpoint_from_base_url(str(account.get("base_url") or ""))
        api_keys = account.get("api_keys")
        if not isinstance(api_keys, list) or not api_keys:
            raise ValueError(f"{name} 没有 api_keys")
        for key_index, value in enumerate(api_keys, 1):
            api_key = str(value).strip()
            if not api_key or api_key.startswith("YOUR_"):  # 占位符视为未填写
                continue
            credentials.append(
                ApiCredential(
                    label=f"{name}/key{key_index}",
                    endpoint=endpoint,
                    api_key=api_key,
                )
            )
    if not credentials:
        raise ValueError(f"账号文件中没有有效 API Key：{path}")
    return credentials


def parse_response(payload: dict[str, Any]) -> str:
    output = payload.get("output")
    if isinstance(output, dict) and "text" in output:
        return str(output.get("text") or "")
    code = payload.get("code") or payload.get("error_code") or "unknown"
    message = payload.get("message") or payload.get("error_message") or payload
    quota_exhausted = is_quota_exhausted(code, message)
    lowered = f"{code} {message}".lower()
    credential_unusable = any(
        marker in lowered
        for marker in ("invalidapikey", "invalid api key", "unauthorized", "authentication")
    )
    retryable = any(
        marker in lowered
        for marker in ("limit", "thrott", "busy", "timeout", "tempor", "频率", "限流")
    ) and not quota_exhausted
    raise ApiCallError(
        f"API 未返回 output.text (code={code}): {safe_error_text(message)}",
        retryable=retryable,
        quota_exhausted=quota_exhausted,
        credential_unusable=credential_unusable,
    )


def invoke_api(
    item: AudioItem,
    *,
    api_key: str,
    endpoint: str,
    model: str,
    language_hint: str | None,
    timeout: float,
) -> tuple[str, dict[str, Any], float]:
    encoded = base64.b64encode(item.audio_path.read_bytes()).decode("ascii")
    data_uri = f"data:audio/wav;base64,{encoded}"
    if len(data_uri.encode("ascii")) > BASE64_REQUEST_LIMIT:
        raise ApiCallError(
            f"Base64 后超过 10MB 请求限制: {item.audio_path}", retryable=False
        )
    parameters: dict[str, Any] = {
        "format": "wav",
        "sample_rate": str(item.sample_rate),
    }
    if model == "qwen-audio-3.1-asr-flash":
        parameters["keep_dialect"] = False
    if language_hint:
        parameters["language_hints"] = [language_hint]
    messages: list[dict[str, Any]] = []
    if item.context.strip():
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": item.context,
                    }
                ],
            }
        )
    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "input_audio",
                    "input_audio": {"data": data_uri},
                }
            ],
        }
    )
    request_body = {
        "model": model,
        "input": {"messages": messages},
        "parameters": parameters,
    }
    request = Request(
        endpoint,
        data=json.dumps(request_body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-DashScope-SSE": "disable",
        },
        method="POST",
    )
    started = time.monotonic()
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", "replace")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        quota_exhausted = is_quota_exhausted(exc.code, detail)
        raise ApiCallError(
            f"HTTP {exc.code}: {safe_error_text(detail)}",
            retryable=exc.code in RETRYABLE_HTTP_CODES and not quota_exhausted,
            quota_exhausted=quota_exhausted,
            credential_unusable=exc.code in {401, 403} and not quota_exhausted,
        ) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise ApiCallError(f"网络错误: {safe_error_text(exc)}", retryable=True) from exc
    latency = time.monotonic() - started
    try:
        response_payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ApiCallError(
            f"API 返回非 JSON: {safe_error_text(raw)}", retryable=False
        ) from exc
    hypothesis = parse_response(response_payload)
    return hypothesis, response_payload, latency


def result_path(items_dir: Path, uttid: str) -> Path:
    return items_dir / f"{uttid}.json"


def read_result(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temp, path)


def process_one(
    item: AudioItem,
    *,
    items_dir: Path,
    credential_pool: CredentialPool,
    key_offset: int,
    model: str,
    language_hint: str | None,
    timeout: float,
    retries: int,
    stop_event: threading.Event,
) -> dict[str, Any]:
    error = ""
    credentials_exhausted = False
    tried_credentials: set[int] = set()
    for attempt in range(max(retries + 1, credential_pool.total)):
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
            hypothesis, response, latency = invoke_api(
                item,
                api_key=credential.api_key,
                endpoint=credential.endpoint,
                model=model,
                language_hint=language_hint,
                timeout=timeout,
            )
            credential_pool.mark_success(credential_index)
            normalized_ref = normalize_zh(item.reference)
            normalized_hyp = normalize_zh(hypothesis)
            substitutions, deletions, insertions = levenshtein_counts(
                normalized_ref, normalized_hyp
            )
            record = {
                "uttid": item.uttid,
                "status": "success",
                "audio_path": str(item.audio_path),
                "duration_seconds": item.duration,
                "sample_rate": item.sample_rate,
                "reference": item.reference,
                "context": item.context,
                "context_characters": len(item.context),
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
                "model": model,
                "credential_label": credential.label,
                "created_at": utc_now(),
                "response": response,
            }
            atomic_write_json(result_path(items_dir, item.uttid), record)
            return record
        except ApiCallError as exc:
            error = str(exc)
            # A recently restored account can intermittently return
            # AccessDenied.Unpurchased from stale gateway replicas even after
            # the same key has completed requests successfully. Treat that
            # specific post-success response as transient; a key that has
            # never worked in this run is still disabled normally below.
            transient_entitlement = (
                exc.credential_unusable
                and "accessdenied.unpurchased" in error.lower()
                and credential_pool.has_succeeded(credential_index)
            )
            if transient_entitlement:
                if attempt >= retries:
                    break
                delay = min(20.0, (2**attempt) + random.random())
                time.sleep(delay)
                continue
            if exc.quota_exhausted or exc.credential_unusable:
                reason = "quota_exhausted" if exc.quota_exhausted else "credential_unusable"
                credentials_exhausted = credential_pool.disable(credential_index, reason)
                if credentials_exhausted:
                    stop_event.set()
                    break
                # Immediately retry this item through another account/key.
                continue
            if attempt >= retries or not exc.retryable:
                break
            delay = min(20.0, (2**attempt) + random.random())
            time.sleep(delay)
        except Exception as exc:  # keep one malformed item from ending the batch
            error = f"{type(exc).__name__}: {safe_error_text(exc)}"
            break
    record = {
        "uttid": item.uttid,
        "status": "error",
        "audio_path": str(item.audio_path),
        "duration_seconds": item.duration,
        "sample_rate": item.sample_rate,
        "reference": item.reference,
        "context": item.context,
        "context_characters": len(item.context),
        "hypothesis": "",
        "attempts": attempt + 1,
        "model": model,
        "error": error,
        "error_type": "credentials_exhausted" if credentials_exhausted else "request_error",
        "credentials_exhausted": credentials_exhausted,
        "created_at": utc_now(),
    }
    atomic_write_json(result_path(items_dir, item.uttid), record)
    return record


def tab_safe(value: Any) -> str:
    return str(value or "").replace("\t", " ").replace("\r", " ").replace("\n", " ")


def write_reports(items: list[AudioItem], output_dir: Path, model: str) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for item in items:
        record = read_result(result_path(output_dir / "items", item.uttid))
        if record is not None:
            records.append(record)
    by_id = {str(record.get("uttid")): record for record in records}
    success = [r for r in records if r.get("status") == "success"]
    scored_success = [r for r in success if str(r.get("reference") or "").strip()]
    failed = [r for r in records if r.get("status") == "error"]
    pending = len(items) - len(by_id)
    ref_chars = sum(int(r.get("reference_characters") or 0) for r in success)
    substitutions = sum(int(r.get("substitutions") or 0) for r in success)
    deletions = sum(int(r.get("deletions") or 0) for r in success)
    insertions = sum(int(r.get("insertions") or 0) for r in success)
    char_errors = substitutions + deletions + insertions
    exact = sum(
        r.get("normalized_reference") == r.get("normalized_hypothesis")
        for r in scored_success
    )
    processed_duration = sum(float(r.get("duration_seconds") or 0.0) for r in records)
    summary = {
        "model": model,
        "total": len(items),
        "completed": len(records),
        "success": len(success),
        "reference_available": sum(bool(item.reference.strip()) for item in items),
        "context_available": sum(bool(item.context.strip()) for item in items),
        "scored_success": len(scored_success),
        "failed": len(failed),
        "pending": pending,
        "total_audio_seconds": sum(item.duration for item in items),
        "processed_audio_seconds": processed_duration,
        "reference_characters": ref_chars,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "character_errors": char_errors,
        "cer": char_errors / ref_chars if ref_chars else None,
        "exact_match_rate": exact / len(scored_success) if scored_success else None,
        "credential_success_counts": dict(
            sorted(
                Counter(
                    str(record.get("credential_label") or "unknown")
                    for record in success
                ).items()
            )
        ),
        "updated_at": utc_now(),
    }
    atomic_write_json(output_dir / "summary.json", summary)

    transcript_lines = []
    for item in items:
        record = by_id.get(item.uttid, {})
        transcript_lines.append(
            f"{item.uttid}\t{tab_safe(record.get('hypothesis'))}\n"
        )
    for transcript_name in ("uttid_text.tsv", "uttid_text.txt"):
        (output_dir / transcript_name).write_text("".join(transcript_lines), encoding="utf-8")

    header = [
        "uttid",
        "status",
        "duration_seconds",
        "reference",
        "hypothesis",
        "substitutions",
        "deletions",
        "insertions",
        "cer",
        "latency_seconds",
        "error",
    ]
    with (output_dir / "per_utterance.tsv").open("w", encoding="utf-8") as handle:
        handle.write("\t".join(header) + "\n")
        for item in items:
            record = by_id.get(item.uttid, {"status": "pending"})
            handle.write(
                "\t".join(
                    tab_safe(record.get(key, item.duration if key == "duration_seconds" else ""))
                    for key in header
                )
                + "\n"
            )
    print(f"识别结果：{export_results(items, output_dir)}（{EXPORT['format']}）")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="用阿里云百炼 Qwen-Audio-3.1-ASR-Flash 批量转写 WAV"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--input", default=None, help="wav.list / wav.scp / 单个音频；给出后不扫描 --data-dir")
    parser.add_argument("--output", default=None, help="识别结果导出文件，默认 <output-dir>/hyp.txt 或 hyp.jsonl")
    parser.add_argument("--format", choices=("text", "json"), default="text", help="text：uttid 结果；json：每行一个 JSON")
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=None,
        help="WAV 目录；相对路径按 --data-dir 解析，默认使用 data-dir/wav",
    )
    parser.add_argument(
        "--reference-file",
        type=Path,
        default=None,
        help="可选 Kaldi text；相对路径按 --data-dir 解析",
    )
    parser.add_argument(
        "--metadata-jsonl",
        type=Path,
        default=None,
        help="可选逐条 JSONL 元数据；相对路径按 --data-dir 解析",
    )
    parser.add_argument(
        "--metadata-key-field",
        default="key",
        help="JSONL 中用于匹配 WAV 文件名 stem 的字段，默认 key",
    )
    parser.add_argument(
        "--reference-field",
        default="",
        help="从 --metadata-jsonl 读取参考文本的字段名，例如 target_text",
    )
    parser.add_argument(
        "--context-field",
        default="",
        help="从 --metadata-jsonl 读取上下文的字段名，例如 long_context",
    )
    parser.add_argument(
        "--only-with-reference",
        action="store_true",
        help="只提交文件名能匹配到非空参考文本的 WAV",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workspace-id", default=os.getenv("DASHSCOPE_WORKSPACE_ID", ""))
    parser.add_argument("--api-key", default=os.getenv("DASHSCOPE_API_KEY", ""))
    parser.add_argument("--endpoint", default="", help="高级用法：覆盖官方北京区端点")
    parser.add_argument(
        "--accounts-file",
        "--config",
        type=Path,
        default=(Path(os.environ["DASHSCOPE_ACCOUNTS_FILE"]) if os.getenv("DASHSCOPE_ACCOUNTS_FILE") else None),
        help="多账号 JSON；设置后忽略单一 workspace/api-key 参数",
    )
    parser.add_argument("--language-hint", default="zh", help="留空则让模型自动检测")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="仅重试已有 error 结果；没有结果的 pending 样本不运行",
    )
    return parser


def main() -> int:
    load_env_file(SCRIPT_DIR / ".env")
    parser = build_parser()
    args = parser.parse_args()
    configure_io(args)
    # .env may have been loaded after argparse defaults were constructed.
    workspace_id = args.workspace_id or os.getenv("DASHSCOPE_WORKSPACE_ID", "").strip()
    data_dir = args.data_dir.expanduser().resolve()
    audio_dir = args.audio_dir.expanduser() if args.audio_dir is not None else None
    if audio_dir is not None and not audio_dir.is_absolute():
        audio_dir = data_dir / audio_dir
    if audio_dir is not None:
        audio_dir = audio_dir.resolve()
    reference_file = (
        args.reference_file.expanduser() if args.reference_file is not None else None
    )
    if reference_file is not None and not reference_file.is_absolute():
        reference_file = data_dir / reference_file
    if reference_file is not None:
        reference_file = reference_file.resolve()
    metadata_jsonl = (
        args.metadata_jsonl.expanduser() if args.metadata_jsonl is not None else None
    )
    if metadata_jsonl is not None and not metadata_jsonl.is_absolute():
        metadata_jsonl = data_dir / metadata_jsonl
    if metadata_jsonl is not None:
        metadata_jsonl = metadata_jsonl.resolve()
    if (args.reference_field or args.context_field) and metadata_jsonl is None:
        parser.error("--reference-field/--context-field 必须配合 --metadata-jsonl")
    output_dir = args.output_dir.expanduser().resolve()
    items = discover_items(
        data_dir,
        audio_dir=audio_dir,
        reference_file=reference_file,
        metadata_jsonl=metadata_jsonl,
        metadata_key_field=args.metadata_key_field,
        reference_field=args.reference_field.strip() or None,
        context_field=args.context_field.strip() or None,
        only_with_reference=args.only_with_reference,
    )
    if args.limit > 0:
        items = items[: args.limit]
    if args.concurrency < 1:
        parser.error("--concurrency 必须大于 0")
    total_duration = sum(item.duration for item in items)
    print(f"数据目录 : {data_dir}")
    print(f"音频目录 : {audio_dir or data_dir / 'wav'}")
    print(f"音频条数 : {len(items):,}")
    print(f"参考覆盖 : {sum(bool(item.reference.strip()) for item in items):,}/{len(items):,}")
    print(f"上下文覆盖: {sum(bool(item.context.strip()) for item in items):,}/{len(items):,}")
    print(f"总时长   : {total_duration / 3600:.3f} 小时 ({total_duration:.1f} 秒)")
    rates = sorted({item.sample_rate for item in items})
    print(f"音频格式 : {rates} Hz/单声道/16-bit PCM WAV（加载时逐条校验）")
    print(f"模型     : {args.model}")
    print(f"结果目录 : {output_dir}")
    if args.dry_run:
        print("dry-run 完成：没有发出 API 请求，也没有创建结果文件。")
        return 0
    accounts_file = args.accounts_file
    if accounts_file is not None:
        accounts_file = accounts_file.expanduser()
        if not accounts_file.is_absolute():
            accounts_file = SCRIPT_DIR / accounts_file
        accounts_file = accounts_file.resolve()
        if not accounts_file.is_file():
            parser.error(f"多账号文件不存在：{accounts_file}")
        credentials = load_account_credentials(accounts_file)
    else:
        api_keys = collect_api_keys(args.api_key)
        if not api_keys:
            parser.error(
                "缺少 DASHSCOPE_API_KEY/DASHSCOPE_API_KEYS；"
                "请复制 .env.example 为 .env 后填写"
            )
        if not args.endpoint and not workspace_id:
            parser.error("缺少 DASHSCOPE_WORKSPACE_ID；北京区官方端点需要业务空间 ID")
        endpoint = args.endpoint or ENDPOINT_TEMPLATE.format(workspace_id=workspace_id)
        credentials = [
            ApiCredential(label=f"default/key{index}", endpoint=endpoint, api_key=key)
            for index, key in enumerate(api_keys, 1)
        ]
    credential_pool = CredentialPool(credentials)
    language_hint = args.language_hint.strip() or None
    output_dir.mkdir(parents=True, exist_ok=True)
    items_dir = output_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    run_items: list[AudioItem] = []
    skipped_success = 0
    successful_credential_labels: set[str] = set()
    for item in items:
        old = read_result(result_path(items_dir, item.uttid))
        if old and old.get("status") == "success":
            label = str(old.get("credential_label") or "")
            if label:
                successful_credential_labels.add(label)
        if args.retry_errors:
            if old and old.get("status") == "error":
                run_items.append(item)
            continue
        if old and old.get("status") == "success":
            skipped_success += 1
        else:
            run_items.append(item)
    # Preserve evidence across a resumed process: if this exact credential
    # label already produced successful records in the same output directory,
    # an occasional AccessDenied.Unpurchased is a transient gateway result,
    # not proof that the key is permanently unusable.
    for credential_index, credential in enumerate(credentials):
        if credential.label in successful_credential_labels:
            credential_pool.mark_success(credential_index)
    if args.retry_errors and not run_items:
        print("没有已有失败项需要重试。")
        summary = write_reports(items, output_dir, args.model)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    print(f"并发数   : {args.concurrency}")
    endpoint_count = len({credential.endpoint for credential in credentials})
    print(
        f"API 凭据 : {len(credentials)} 把 / {endpoint_count} 个账号端点"
        "（并发轮询；Key 内容不写入日志）"
    )
    print(f"本次请求 : {len(run_items):,}（已成功跳过 {skipped_success:,}）")
    started = time.monotonic()
    completed_now = successes_now = failed_now = stopped_now = 0
    credential_successes_now: Counter[str] = Counter()
    quota_stop = False
    stop_event = threading.Event()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures: dict[Any, AudioItem] = {}
        next_index = 0

        def submit_until_full() -> None:
            nonlocal next_index
            while (
                not stop_event.is_set()
                and next_index < len(run_items)
                and len(futures) < args.concurrency
            ):
                item = run_items[next_index]
                future = pool.submit(
                    process_one,
                    item,
                    items_dir=items_dir,
                    credential_pool=credential_pool,
                    key_offset=next_index,
                    model=args.model,
                    language_hint=language_hint,
                    timeout=args.timeout,
                    retries=args.retries,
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
                except Exception as exc:  # defensive: worker normally converts errors
                    record = {"status": "error", "error": str(exc)}
                status = record.get("status")
                if status == "stopped":
                    stopped_now += 1
                else:
                    completed_now += 1
                    if status == "success":
                        successes_now += 1
                        credential_successes_now[
                            str(record.get("credential_label") or "unknown")
                        ] += 1
                    else:
                        failed_now += 1
                if record.get("credentials_exhausted"):
                    quota_stop = True
                    stop_event.set()
                elapsed = max(time.monotonic() - started, 1e-9)
                rate = completed_now / elapsed
                remaining = len(run_items) - completed_now - stopped_now
                eta = remaining / rate if rate and not stop_event.is_set() else 0.0
                progress_ratio = completed_now / len(run_items)
                bar_width = 28
                filled = min(bar_width, int(progress_ratio * bar_width))
                progress_bar = "█" * filled + "░" * (bar_width - filled)
                key_progress = ",".join(
                    str(credential_successes_now.get(credential.label, 0))
                    for credential in credentials
                )
                with PRINT_LOCK:
                    print(
                        f"\r[{progress_bar}] {completed_now:,}/{len(run_items):,} "
                        f"({progress_ratio:6.2%}) | 成功 {successes_now:,} "
                        f"失败 {failed_now:,} | {rate:.2f} 条/s | "
                        + (
                            "额度耗尽，正在停止 "
                            if stop_event.is_set()
                            else f"ETA {eta / 60:.1f} 分钟 "
                        )
                        + f"| K1..K{len(credentials)}成功 [{key_progress}] "
                        + f"| 最近 {item.uttid}",
                        end="",
                        flush=True,
                    )
            submit_until_full()
    if run_items:
        print()
    summary = write_reports(items, output_dir, args.model)
    cer_text = f"{summary['cer']:.4%}" if summary["cer"] is not None else "N/A"
    print(
        f"完成：success={summary['success']:,}, failed={summary['failed']:,}, "
        f"pending={summary['pending']:,}, CER={cer_text}"
    )
    print(f"汇总：{output_dir / 'summary.json'}")
    print(f"逐条：{output_dir / 'per_utterance.tsv'}")
    print(f"转写：{output_dir / 'uttid_text.tsv'}")
    print(f"两列 TXT：{output_dir / 'uttid_text.txt'}")
    if quota_stop:
        print(
            "检测到所有账号凭据均额度耗尽或不可用：已停止继续提交请求；"
            "成功结果可直接断点续跑。"
        )
        print(json.dumps(credential_pool.status(), ensure_ascii=False, indent=2))
        return 3
    return 0 if summary["failed"] == 0 and summary["pending"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
