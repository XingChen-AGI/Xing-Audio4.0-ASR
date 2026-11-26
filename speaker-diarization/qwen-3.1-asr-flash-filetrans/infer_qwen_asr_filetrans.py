#!/usr/bin/env python3
"""Test Qwen file transcription with Kaldi/Lhotse input and STM/Lhotse output.

Use --bailian-upload for free temporary storage, --url-scp for hosted audio,
or --oss-upload for your own OSS bucket. Local uploads use the exact cut as a
mono PCM16 WAV. See docs/README.md for examples.
"""

from __future__ import annotations

import argparse
import asr_filetrans_common as common
import asyncio
import gzip
import io
import json
import logging
import math
import os
import sys
import tempfile
import uuid
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from time import monotonic
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import quote, urlsplit


# API Key 预留位置；也可以通过 DASHSCOPE_API_KEY 或 --api-key 设置。
API_KEY = ""
MODEL = "qwen-audio-3.1-asr-flash-filetrans"
BAILIAN_MAX_FILE_BYTES = 1024**3
BAILIAN_URL_LIFETIME = 48 * 3600
RESULT_STATUS_KEY = "qwen_asr_filetrans"
LOG = logging.getLogger("qwen_asr_filetrans")


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    speaker: str
    text: str


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cuts", type=Path, help="Lhotse cuts.jsonl[.gz].")
    source.add_argument("--wav-scp", type=Path, help="Kaldi '<utt-id> <local-audio-path>' rows.")
    urls = parser.add_mutually_exclusive_group()
    urls.add_argument("--url-scp", type=Path, help="'<cut-id/utt-id> <HTTP(S)-or-temporary-oss://-URL>' rows; audio must span the exact cut.")
    urls.add_argument("--oss-upload", action="store_true", help="Upload each local cut as mono WAV to your OSS bucket.")
    urls.add_argument("--bailian-upload", "--bailian-temp-upload", action="store_true", help="Upload each local cut to Bailian temporary storage using only the API Key.")
    parser.add_argument("--bailian-upload-qps", type=float, default=100.0, help="Maximum upload-policy requests per second in this process, including retries; must be in (0, 100].")
    parser.add_argument("--bailian-max-upload-mb", type=float, default=0, help="Maximum cumulative attempted WAV upload size for this run (MiB); 0 means no user-specified limit.")
    parser.add_argument("--cleanup-uploaded-audio", action="store_true", help="Delete this run's own-OSS audio after successful inference and result saving; requires --oss-upload.")
    parser.add_argument("--concurrency", type=int, default=8, help="Maximum number of simultaneous audio workflows, including pending ASR tasks.")
    parser.add_argument("--upload-concurrency", type=int, default=2, help="Maximum simultaneous local audio encodes/uploads; bounds WAV memory usage.")
    parser.add_argument("--submit-rpm", type=float, default=600, help="Shared ASR submission rate per minute, at most 600.")
    parser.add_argument("--poll-qps", type=float, default=20, help="Shared task-query rate, at most 100; values above 20 require an expanded service quota.")
    parser.add_argument("--output", type=Path, help=".jsonl[.gz]: Lhotse cuts; other suffixes: STM. Default follows the reference script.")
    parser.add_argument("--rttm", action="store_true", help="Also save Kaldi RTTM to hyp.rttm beside --output (cut IDs, relative times, channel 1).")
    parser.add_argument("--recover-raw", action="store_true", help="Offline: reparse raw and replace output only; no API calls.")
    parser.add_argument("--raw", nargs="?", const="AUTO", help="Save original recognition transcripts only, one record per cut; defaults to raw.jsonl beside output.")
    parser.add_argument("--logging", type=Path, help="Service event JSONL[.gz] path; defaults to logging.jsonl beside output, always enabled.")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--api-key", default="", help="Overrides DASHSCOPE_API_KEY and the API_KEY placeholder.")
    parser.add_argument("--workspace-id", default=os.getenv("DASHSCOPE_WORKSPACE_ID", ""))
    parser.add_argument("--region", choices=["cn-beijing", "ap-southeast-1"], default="cn-beijing")
    parser.add_argument("--base-url", default="", help="DashScope root or /api/v1 URL; overrides region/workspace.")
    parser.add_argument("--language-hints", nargs="+", help="Up to four language codes, e.g. zh en; default: automatic.")
    parser.add_argument("--no-diarization", dest="diarization", action="store_false", help="Disable speaker diarization (enabled by default).")
    parser.add_argument("--speaker-count", type=int, help="Optional speaker-count hint (2..100).")
    parser.add_argument("--keep-dialect", action="store_true")
    parser.add_argument("--poll-interval", type=float, default=3.0)
    parser.add_argument("--task-timeout", type=float, default=7200.0)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--get-retries", type=int, default=3, help="Retries for network errors/429/5xx on GET; task submission is never automatically retried.")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="Maximum number of inputs; 0 means all.")
    parser.add_argument("--audio-root", type=Path, help="Prefix relative Lhotse recording paths; without it, use the manifest paths unchanged.")
    parser.add_argument("--mono-mode", choices=["first", "mixdown"], default="first", help="How local uploads handle the channels selected by the input cut.")
    parser.add_argument("--oss-endpoint", default=os.getenv("OSS_ENDPOINT", ""))
    parser.add_argument("--oss-bucket", default=os.getenv("OSS_BUCKET_NAME", ""))
    parser.add_argument("--oss-prefix", default="qwen-asr-filetrans")
    parser.add_argument("--oss-url-expiry", type=int, default=86400, help="Signed download URL lifetime in seconds.")
    parser.add_argument("--continue-on-error", action="store_true", help="Continue scheduling after failures; otherwise stop new work and finish already started tasks. Exit code is still 1.")
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--resume", action="store_true", help="Skip saved successful inputs, retry failures, and append raw/service logs.")
    existing.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if not args.recover_raw and not (args.url_scp or args.oss_upload or args.bailian_upload):
        parser.error("one of --url-scp, --oss-upload, --bailian-upload is required")
    return args


def validate_args(args: argparse.Namespace) -> None:
    for name in ("poll_interval", "task_timeout", "request_timeout", "bailian_upload_qps", "submit_rpm", "poll_qps"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive and finite.")
    if args.bailian_upload_qps > 100:
        raise ValueError("--bailian-upload-qps cannot exceed the service limit of 100 QPS.")
    if args.submit_rpm > 600:
        raise ValueError("--submit-rpm cannot exceed the published model limit of 600 RPM.")
    if args.poll_qps > 100:
        raise ValueError("--poll-qps cannot exceed the maximum expanded query quota of 100 QPS.")
    if args.concurrency < 1 or args.upload_concurrency < 1:
        raise ValueError("--concurrency and --upload-concurrency must be positive integers.")
    if min(args.offset, args.limit, args.get_retries) < 0:
        raise ValueError("--offset, --limit and --get-retries must be nonnegative.")
    if args.language_hints and len(args.language_hints) > 4:
        raise ValueError("--language-hints accepts at most four codes.")
    if args.speaker_count is not None and (not args.diarization or not 2 <= args.speaker_count <= 100):
        raise ValueError("--speaker-count requires diarization and a value in 2..100.")
    if args.oss_upload and args.oss_url_expiry <= args.task_timeout + args.request_timeout:
        raise ValueError("--oss-url-expiry must exceed --task-timeout + --request-timeout.")
    if not math.isfinite(args.bailian_max_upload_mb) or args.bailian_max_upload_mb < 0:
        raise ValueError("--bailian-max-upload-mb must be nonnegative and finite.")
    if args.bailian_upload and args.task_timeout + args.request_timeout >= BAILIAN_URL_LIFETIME:
        raise ValueError("Bailian temporary URLs expire after 48 hours; reduce --task-timeout.")
    if args.cleanup_uploaded_audio and not args.oss_upload:
        raise ValueError("--cleanup-uploaded-audio requires --oss-upload; the temporary getPolicy/OSS flow has no documented delete endpoint.")


def output_paths(args: argparse.Namespace) -> tuple[Path, Path | None, Path]:
    source = (args.cuts or args.wav_scp).expanduser()
    output = args.output or (source.parent / "cuts_hyp.jsonl.gz" if args.cuts else source.with_suffix(".stm"))
    output = output.expanduser()
    raw = None if args.raw is None else (output.parent / "raw.jsonl" if args.raw == "AUTO" else Path(args.raw).expanduser())
    service_log = (args.logging or output.parent / "logging.jsonl").expanduser()
    protected = {path.expanduser().resolve() for path in (args.cuts, args.wav_scp, args.url_scp) if path is not None}
    paths = [path for path in (output, raw, service_log) if path is not None]
    if getattr(args, "rttm", False):
        paths.append(output.parent / "hyp.rttm")
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("--raw, --output, --logging and hyp.rttm must use different paths.")
    for path in paths:
        if path is None:
            continue
        if path.resolve() in protected:
            raise ValueError(f"Cannot overwrite an input manifest: {path}")
        if path.exists() and not (args.overwrite or args.resume):
            raise FileExistsError(f"{path} already exists; use --resume to continue or --overwrite to replace it.")
    return output, raw, service_log


def iter_rows(path: Path) -> Iterator[tuple[str, str]]:
    seen = set()
    with path.expanduser().open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line or line.startswith(("#", ";;")):
                continue
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"{path}:{number}: expected '<id> <path-or-URL>'.")
            identity, value = parts
            if identity in seen:
                raise ValueError(f"{path}:{number}: duplicate ID {identity!r}.")
            seen.add(identity)
            yield identity, value


def public_url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme not in ("http", "https") or not parsed.netloc or any(c.isspace() for c in value):
        raise ValueError("Audio/result URL must be an HTTP(S) URL without whitespace.")
    return value


def audio_file_url(value: str) -> str:
    parsed = urlsplit(value)
    if parsed.scheme != "oss":
        return public_url(value)
    if (not parsed.netloc or not parsed.path.strip("/") or parsed.query or parsed.fragment
            or any(c.isspace() for c in value)):
        raise ValueError("Temporary audio URL must have the form oss://bucket/path/to/file.")
    return value


def iter_cuts(args: argparse.Namespace) -> Iterator[Any]:
    from lhotse import CutSet, MonoCut, Recording

    if args.cuts:
        source = CutSet.from_file(args.cuts.expanduser())
        if args.audio_root:
            source = source.with_path_prefix(args.audio_root.expanduser())
        yield from source
        return
    path = args.wav_scp.expanduser().resolve()
    for identity, value in iter_rows(path):
        if value.endswith("|") or value.startswith("|"):
            raise ValueError(f"{identity}: Kaldi pipes are unsupported; materialize the audio first.")
        audio = Path(value).expanduser()
        if not audio.is_absolute():
            audio = path.parent / audio
        recording = Recording.from_file(audio.resolve(), recording_id=identity)
        yield MonoCut(id=identity, start=0.0, duration=recording.duration,
                      channel=recording.channel_ids[0], recording=recording)


def encode_cut_wav(cut: Any, mono_mode: str, max_bytes: int) -> io.BytesIO:
    import numpy as np
    import soundfile as sf

    audio = np.asarray(cut.load_audio(), dtype=np.float32)
    if audio.ndim != 2 or not audio.shape[0] or not audio.shape[1]:
        raise ValueError(f"{cut.id}: expected nonempty [channels, samples] audio.")
    mono = audio.mean(axis=0) if mono_mode == "mixdown" else audio[0]
    if not np.isfinite(mono).all():
        raise ValueError(f"{cut.id}: audio contains NaN/Inf.")
    if mono.size * 2 + 44 > max_bytes:
        raise ValueError(f"{cut.id}: PCM16 WAV exceeds the {max_bytes / 1024**2:g} MiB upload limit.")
    buffer = io.BytesIO()
    sf.write(buffer, mono, cut.sampling_rate, format="WAV", subtype="PCM_16")
    if buffer.tell() > max_bytes:
        raise ValueError(f"{cut.id}: encoded WAV exceeds the upload limit.")
    buffer.seek(0)
    return buffer


class OssUploader:
    def __init__(self, args: argparse.Namespace):
        import oss2

        key_id = os.getenv("OSS_ACCESS_KEY_ID", "")
        key_secret = os.getenv("OSS_ACCESS_KEY_SECRET", "")
        if not all((key_id, key_secret, args.oss_endpoint, args.oss_bucket)):
            raise ValueError("--oss-upload requires OSS_ACCESS_KEY_ID, OSS_ACCESS_KEY_SECRET, OSS_ENDPOINT and OSS_BUCKET_NAME (endpoint/bucket also accept CLI flags).")
        endpoint = args.oss_endpoint
        if "://" not in endpoint:
            endpoint = "https://" + endpoint
        public_url(endpoint)
        if "-internal." in urlsplit(endpoint).netloc:
            raise ValueError("Use a public OSS endpoint so the ASR service can download the signed URL.")
        token = os.getenv("OSS_SECURITY_TOKEN", "")
        auth = oss2.StsAuth(key_id, key_secret, token) if token else oss2.Auth(key_id, key_secret)
        self.bucket = oss2.Bucket(auth, endpoint, args.oss_bucket, connect_timeout=args.request_timeout)
        self.prefix = f"{args.oss_prefix.strip('/')}/{uuid.uuid4().hex}".lstrip("/")
        self.expiry = args.oss_url_expiry
        self.mono_mode = args.mono_mode
        self.owned_urls: dict[str, str] = {}

    def upload(self, cut: Any) -> str:
        key = f"{self.prefix}/{uuid.uuid4().hex}.wav"
        with encode_cut_wav(cut, self.mono_mode, 2 * 1024**3) as buffer:
            self.bucket.put_object(key, buffer, headers={"Content-Type": "audio/wav"})
        # Keep uploaded objects available while asynchronous jobs may still run.
        url = public_url(self.bucket.sign_url("GET", key, self.expiry, slash_safe=True))
        self.owned_urls[url] = key
        return url

    def cleanup(self, url: str, capture: Callable[[dict[str, Any]], None]) -> None:
        if url not in self.owned_urls:
            raise ValueError("Cleanup is restricted to audio uploaded by this uploader instance.")
        key = self.owned_urls[url]
        result = self.bucket.delete_object(key)
        capture({"stage": "cleanup", "object_key": key, "status_code": result.status})
        if not 200 <= result.status < 300:
            raise RuntimeError(f"OSS cleanup failed: HTTP {result.status}.")
        del self.owned_urls[url]


class RequestRateLimiter:
    """Share paced admission among coroutines, without catch-up bursts."""

    def __init__(self, qps: float):
        self.interval = math.nextafter(1.0 / qps, math.inf)
        self.next_request_at: float | None = None
        self.lock = asyncio.Lock()

    async def acquire(self, deadline: float | None = None) -> None:
        async with self.lock:
            now = monotonic()
            while self.next_request_at is not None and now < self.next_request_at:
                delay = self.next_request_at - now
                if deadline is not None and now + delay >= deadline:
                    raise TimeoutError("Task timeout while waiting for API rate limit.")
                await asyncio.sleep(delay)
                now = monotonic()
            if deadline is not None and now >= deadline:
                raise TimeoutError("Task timeout while waiting for API rate limit.")
            self.next_request_at = math.nextafter(now + self.interval, math.inf)


class FiletransClient:
    def __init__(self, args: argparse.Namespace, api_key: str, session: Any):
        self.args = args
        self.session = session
        self.upload_policy_limiter = RequestRateLimiter(args.bailian_upload_qps)
        self.submit_limiter = RequestRateLimiter(args.submit_rpm / 60)
        self.poll_limiter = RequestRateLimiter(args.poll_qps)
        if args.base_url:
            base = args.base_url.rstrip("/")
            public_url(base)
            self.base = base if base.endswith("/api/v1") else base + "/api/v1"
        elif args.workspace_id:
            if any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in args.workspace_id):
                raise ValueError("Invalid workspace ID.")
            self.base = f"https://{args.workspace_id}.{args.region}.maas.aliyuncs.com/api/v1"
        else:
            host = "dashscope.aliyuncs.com" if args.region == "cn-beijing" else "dashscope-intl.aliyuncs.com"
            self.base = f"https://{host}/api/v1"
        self.headers = {"Authorization": f"Bearer {api_key}"}

    async def request(self, method: str, url: str, *, stage: str,
                capture: Callable[[dict[str, Any]], None], deadline: float | None = None,
                redact: Callable[[Any], Any] | None = None,
                **kwargs: Any) -> dict[str, Any]:
        import httpx

        attempts = self.args.get_retries + 1 if method == "GET" else 1
        for attempt in range(attempts):
            if method == "GET" and url == self.base + "/uploads":
                await self.upload_policy_limiter.acquire(deadline)
            elif stage == "submit":
                await self.submit_limiter.acquire(deadline)
            elif stage == "poll":
                await self.poll_limiter.acquire(deadline)
            timeout = self.args.request_timeout
            if deadline is not None:
                timeout = min(timeout, deadline - monotonic())
                if timeout <= 0:
                    raise TimeoutError(f"Task timeout during {stage}.")
            try:
                # Bound the whole request, in addition to HTTPX's I/O timeouts.
                async with asyncio.timeout(timeout):
                    response = await self.session.request(method, url, timeout=timeout, **kwargs)
            except (httpx.RequestError, TimeoutError) as exc:
                capture({"stage": stage, "method": method, "url": url,
                         "attempt": attempt + 1, "network_error": str(exc)})
                if attempt + 1 == attempts:
                    raise
            else:
                try:
                    payload = response.json()
                except ValueError:
                    payload = {"body": response.text}
                visible_payload = redact(payload) if redact else payload
                capture({"stage": stage, "method": method, "url": url, "attempt": attempt + 1,
                         "status_code": response.status_code, "response": visible_payload})
                if 200 <= response.status_code < 300:
                    if not isinstance(payload, dict):
                        raise ValueError(f"{stage}: expected a JSON object.")
                    if payload.get("code"):
                        raise RuntimeError(f"{stage}: {visible_payload.get('code')}: {visible_payload.get('message', '')}")
                    return payload
                if (response.status_code != 429 and response.status_code < 500) or attempt + 1 == attempts:
                    error_type = common.RemoteTaskFailed if stage in ("poll", "transcription") and response.status_code in (404, 410) else RuntimeError
                    raise error_type(f"{stage}: HTTP {response.status_code}: {visible_payload}")
            delay = min(2.0**attempt, 10.0)
            if deadline is not None:
                delay = min(delay, max(0.0, deadline - monotonic()))
            await asyncio.sleep(delay)
        raise RuntimeError(f"{stage}: exhausted requests.")

    async def transcribe(self, audio_url: str, capture: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        parameters: dict[str, Any] = {"channel_id": [0], "diarization_enabled": self.args.diarization}
        if self.args.language_hints:
            parameters["language_hints"] = self.args.language_hints
        if self.args.speaker_count is not None:
            parameters["speaker_count"] = self.args.speaker_count
        if self.args.keep_dialect:
            parameters["keep_dialect"] = True
        resource = audio_file_url(audio_url)
        headers = {**self.headers, "X-DashScope-Async": "enable"}
        if resource.startswith("oss://"):
            headers["X-DashScope-OssResourceResolve"] = "enable"
        payload = {"model": self.args.model, "input": {"file_urls": [resource]}, "parameters": parameters}
        capture({"stage": "request", "request": payload})
        submitted = await self.request("POST", self.base + "/services/audio/asr/transcription",
                                 stage="submit", capture=capture, json=payload,
                                 headers=headers)
        task_id = submitted.get("output", {}).get("task_id")
        if not task_id:
            raise RuntimeError("Submission response has no output.task_id.")
        LOG.info("Submitted task_id=%s", task_id)
        return await self.wait_for_task(str(task_id), capture)

    async def resume_task(self, task: dict, capture: Callable) -> dict:
        request = task["request_event"].get("request", {})
        if (request.get("model") != self.args.model
                or request.get("parameters", {}).get("diarization_enabled") != self.args.diarization
                or task["submit_url"] != self.base + "/services/audio/asr/transcription"):
            raise ValueError("Saved Qwen task configuration/endpoint differs from current arguments.")
        return await self.wait_for_task(str(task["response"]["output"]["task_id"]), capture)

    async def wait_for_task(self, task_id: str, capture: Callable) -> dict:
        deadline = monotonic() + self.args.task_timeout
        task_url = self.base + "/tasks/" + quote(str(task_id), safe="")
        while True:
            result = await self.request("GET", task_url, stage="poll", capture=capture,
                                  deadline=deadline, headers=self.headers)
            output = result.get("output", {})
            status = output.get("task_status")
            if status == "SUCCEEDED":
                break
            if status in ("FAILED", "CANCELED", "UNKNOWN"):
                raise common.RemoteTaskFailed(f"Task {task_id}: {status}: {output}")
            if status not in ("PENDING", "RUNNING"):
                raise RuntimeError(f"Task {task_id}: {status}: {output}")
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Task {task_id} timed out; it may still be running on the server.")
            await asyncio.sleep(min(self.args.poll_interval, remaining))
        results = output.get("results", [])
        if len(results) != 1:
            raise RuntimeError(f"Task {task_id}: expected one file result, got {len(results)}.")
        file_result = results[0]
        if file_result.get("subtask_status") != "SUCCEEDED":
            raise common.RemoteTaskFailed(f"Task {task_id}: file transcription failed: {file_result}")
        url = public_url(file_result.get("transcription_url", ""))
        # A signed result URL needs no DashScope Authorization header.
        return await self.request("GET", url, stage="transcription", capture=capture,
                            deadline=deadline, headers={})


def redact_upload_policy(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    result = dict(payload)
    if isinstance(payload.get("data"), dict):
        result["data"] = {key: "<redacted>" if key in ("policy", "signature", "oss_access_key_id") else value
                          for key, value in payload["data"].items()}
    return result


class BailianUploader:
    """Use the documented getPolicy + OSS multipart temporary upload flow."""

    def __init__(self, args: argparse.Namespace, client: FiletransClient):
        self.client = client
        self.mono_mode = args.mono_mode
        self.budget_bytes = args.bailian_max_upload_mb * 1024**2
        self.uploaded_bytes = 0

    async def upload(self, cut: Any, capture: Callable[[dict[str, Any]], None]) -> str:
        buffer = await asyncio.to_thread(encode_cut_wav, cut, self.mono_mode, BAILIAN_MAX_FILE_BYTES)
        with buffer:
            size = buffer.getbuffer().nbytes
            if self.budget_bytes and self.uploaded_bytes + size > self.budget_bytes:
                raise ValueError("Bailian upload would exceed --bailian-max-upload-mb for this run.")
            response = await self.client.request(
                "GET", self.client.base + "/uploads", stage="upload_policy", capture=capture,
                params={"action": "getPolicy", "model": self.client.args.model},
                headers={**self.client.headers, "Content-Type": "application/json"},
                redact=redact_upload_policy,
            )
            policy = response.get("data")
            required = ("policy", "signature", "oss_access_key_id", "upload_dir",
                        "upload_host", "x_oss_object_acl", "x_oss_forbid_overwrite")
            if not isinstance(policy, dict) or any(not policy.get(key) for key in required):
                raise ValueError("Upload policy is missing required credential/form fields.")
            for field, amount in (("max_file_size_mb", size),
                                  ("capacity_limit_mb", self.uploaded_bytes + size)):
                if field in policy:
                    limit = float(policy[field]) * 1024**2
                    if not math.isfinite(limit) or limit <= 0 or amount > limit:
                        raise ValueError(f"WAV upload exceeds the policy's {field}; no file was uploaded.")
            filename = f"{uuid.uuid4().hex}.wav"
            key = f"{policy['upload_dir'].rstrip('/')}/{filename}"
            resource = audio_file_url("oss://" + key)
            fields = [
                ("OSSAccessKeyId", (None, str(policy["oss_access_key_id"]))),
                ("Signature", (None, str(policy["signature"]))),
                ("policy", (None, str(policy["policy"]))),
                ("x-oss-object-acl", (None, str(policy["x_oss_object_acl"]))),
                ("x-oss-forbid-overwrite", (None, str(policy["x_oss_forbid_overwrite"]))),
                ("key", (None, key)),
                ("success_action_status", (None, "200")),
                ("file", (filename, buffer, "audio/wav")),
            ]
            secrets = [str(policy[field]) for field in ("policy", "signature", "oss_access_key_id")]

            def redact_upload_response(payload: Any) -> Any:
                encoded = json.dumps(payload, ensure_ascii=False)
                for secret in secrets:
                    encoded = encoded.replace(json.dumps(secret, ensure_ascii=False)[1:-1], "<redacted>")
                return json.loads(encoded)

            upload_host = public_url(policy["upload_host"])
            # Recheck after awaiting the policy: another coroutine may have
            # reserved bytes. These checks and reservation contain no await.
            if self.budget_bytes and self.uploaded_bytes + size > self.budget_bytes:
                raise ValueError("Bailian upload would exceed --bailian-max-upload-mb for this run.")
            capacity = policy.get("capacity_limit_mb")
            if capacity is not None and self.uploaded_bytes + size > float(capacity) * 1024**2:
                raise ValueError("WAV upload exceeds the policy's capacity_limit_mb; no file was uploaded.")
            # A timed-out POST may already have stored its object remotely.
            # Reserve its size before sending, even if the response is lost.
            self.uploaded_bytes += size
            await self.client.request("POST", upload_host, stage="upload",
                                capture=capture, files=fields, headers={},
                                redact=redact_upload_response)
            capture({"stage": "upload_url", "audio_url": resource, "file_size_bytes": size,
                     "uploaded_bytes_this_run": self.uploaded_bytes,
                     "expires_in_seconds": BAILIAN_URL_LIFETIME})
            LOG.info("%s: temporary upload complete (%d bytes)", cut.id, size)
            return resource


def parse_segments(transcription: dict[str, Any], duration: float,
                   capture: Callable[[dict[str, Any]], None] | None = None) -> list[Segment]:
    remote_duration = transcription.get("properties", {}).get("original_duration_in_milliseconds")
    if remote_duration is not None:
        remote_seconds = float(remote_duration) / 1000.0
        if not math.isfinite(remote_seconds) or abs(remote_seconds - duration) > 0.05:
            raise ValueError(f"URL audio duration {remote_seconds} differs from cut duration {duration}; the URL must refer to the exact cut.")
    transcripts = transcription.get("transcripts")
    if not isinstance(transcripts, list):
        raise ValueError("Recognition JSON has no transcripts array.")
    segments = []
    for transcript in transcripts:
        if transcript.get("channel_id", 0) != 0:
            continue
        sentences = transcript.get("sentences", [])
        if not sentences:
            if str(transcript.get("text", "")).strip():
                raise ValueError("Recognition text has no sentence timestamps; refusing to invent alignment.")
            continue
        for sentence_index, sentence in enumerate(sentences):
            text = str(sentence.get("text", "")).strip()
            if not text:
                continue
            start = float(sentence["begin_time"]) / 1000.0
            end = float(sentence["end_time"]) / 1000.0
            if not math.isfinite(start) or not math.isfinite(end):
                raise ValueError(f"Invalid sentence timestamps: {start}, {end}.")
            if end <= start:
                message = f"Skipping sentence with nonpositive duration: {start}, {end}."
                if capture:
                    capture({"stage": "warning", "reason": "nonpositive_sentence_duration",
                             "message": message, "sentence_index": sentence_index,
                             "sentence_id": sentence.get("sentence_id"),
                             "begin_time": sentence["begin_time"], "end_time": sentence["end_time"]})
                else:
                    LOG.warning("%s", message)
                continue
            if start < -0.05 or end > duration + 0.05:
                raise ValueError(f"Sentence [{start}, {end}] is outside cut duration {duration}; check that URL audio matches the cut.")
            start, end = max(0.0, start), min(duration, end)
            if end <= start:
                raise ValueError("Sentence has no overlap with the input cut.")
            speaker_id = sentence.get("speaker_id")
            speaker = "S00" if speaker_id is None else (f"S{speaker_id:02d}" if isinstance(speaker_id, int) else str(speaker_id))
            segments.append(Segment(start, end, speaker, text))
    return sorted(segments, key=lambda segment: (segment.start, segment.end))


def hypothesis_cut(cut: Any, segments: list[Segment], succeeded: bool = True) -> Any:
    from lhotse import SupervisionSegment
    from lhotse.utils import fastcopy

    supervisions = [SupervisionSegment(
        id=f"{cut.id}-hyp-{index:04d}", recording_id=cut.recording_id,
        start=segment.start, duration=segment.end - segment.start,
        channel=cut.channel, text=segment.text, speaker=segment.speaker,
    ) for index, segment in enumerate(segments)]
    custom = dict(cut.custom or {})
    custom[RESULT_STATUS_KEY] = {"status": "succeeded" if succeeded else "failed"}
    return fastcopy(cut, supervisions=supervisions, custom=custom)


def stm_lines(cut_id: str, segments: list[Segment]) -> Iterator[str]:
    if not cut_id or any(c.isspace() for c in cut_id):
        raise ValueError("STM requires a nonempty cut ID without whitespace.")
    for segment in segments:
        speaker = "_".join(segment.speaker.split()) or "S00"
        text = " ".join(segment.text.split())
        yield f"{cut_id} 1 {speaker} {segment.start:.3f} {segment.end:.3f} {text}\n"


def write_jsonl(stream: Any, value: dict[str, Any]) -> None:
    stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    stream.flush()


def ensure_append_separator(path: Path, compressed: bool) -> None:
    if not path.exists() or not path.stat().st_size:
        return
    opener = gzip.open if compressed else open
    with opener(path, "rb") as stream:
        if compressed:
            last = b""
            for chunk in iter(lambda: stream.read(1024**2), b""):
                last = chunk[-1:]
        else:
            stream.seek(-1, os.SEEK_END)
            last = stream.read(1)
    if last and last not in (b"\n", b"\r"):
        with opener(path, "at", encoding="utf-8") as stream:
            stream.write("\n")


def open_jsonl(stack: ExitStack, path: Path, append: bool = False) -> Any:
    if append:
        ensure_append_separator(path, compressed=path.name.endswith(".gz"))
    opener = gzip.open if path.name.endswith(".gz") else open
    return stack.enter_context(opener(path, "at" if append else "wt", encoding="utf-8"))


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON; repair the file before resuming.") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object.")
            yield record


def resume_ids(output: Path, service_log: Path, lhotse_output: bool) -> tuple[set[str], set[str]]:
    """Only persisted successes count; legacy empty cuts need service evidence."""
    if not output.exists():
        return set(), set()
    states: dict[str, str] = {}
    silent: set[str] = set()
    saved_segments: dict[str, int] = {}
    checkpointed: set[str] = set()
    output_label = str(output.resolve())
    if service_log.exists():
        for event in iter_jsonl(service_log):
            if "output_path" in event and event["output_path"] != output_label:
                continue
            identity = event.get("cut_id")
            if identity is None:
                continue
            identity = str(identity)
            stage = event.get("stage")
            if "output_path" in event and stage in ("request", "error", "cancelled", "transcription", "result_saved"):
                checkpointed.add(identity)
            if stage == "request":
                states[identity] = "started"
                saved_segments.pop(identity, None)
            elif stage in ("error", "cancelled"):
                states[identity] = "failed"
            elif stage == "result_saved":
                states[identity] = event["status"]
                saved_segments[identity] = event.get("segments", -1)
                if event.get("segments") == 0:
                    silent.add(identity)
                else:
                    silent.discard(identity)
            elif stage == "transcription" and 200 <= event.get("status_code", 0) < 300:
                response = event.get("response", {})
                if isinstance(response, dict) and not response.get("code"):
                    states[identity] = "downloaded"
    completed: set[str] = set()
    retry: set[str] = set()
    if lhotse_output:
        for record in iter_jsonl(output):
            identity = str(record["id"])
            if identity in completed or identity in retry:
                raise ValueError(f"{output}: duplicate cut ID {identity!r}; repair the file before resuming.")
            marker = (record.get("custom") or {}).get(RESULT_STATUS_KEY, {})
            status = marker.get("status") if isinstance(marker, dict) else None
            if status is not None:
                succeeded = status == "succeeded"
            else:
                succeeded = states.get(identity) != "failed" and (
                    bool(record.get("supervisions")) or states.get(identity) in ("succeeded", "downloaded")
                )
            (completed if succeeded else retry).add(identity)
    else:
        row_counts: dict[str, int] = {}
        with output.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip() or line.startswith(";;"):
                    continue
                fields = line.split(maxsplit=5)
                if len(fields) != 6:
                    raise ValueError(f"{output}:{number}: invalid STM row; repair the file before resuming.")
                row_counts[fields[0]] = row_counts.get(fields[0], 0) + 1
        for identity, rows in row_counts.items():
            if identity in checkpointed:
                succeeded = states.get(identity) == "succeeded" and saved_segments.get(identity) == rows
            else:
                succeeded = states.get(identity) != "failed"
            (completed if succeeded else retry).add(identity)
        # Silent successful STM inputs have no rows: the post-flush log is their checkpoint.
        completed.update(identity for identity in silent if states.get(identity) == "succeeded")
    return completed, retry


def remove_retry_results(path: Path, retry: set[str], lhotse_output: bool) -> None:
    """Atomically remove failure placeholders/incomplete rows before appending retries."""
    if not retry:
        return
    suffix = (".jsonl.gz" if path.name.endswith(".gz") else ".jsonl") if lhotse_output else ".stm"
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".qwen-resume-", suffix=suffix, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with ExitStack() as stack:
            stream = open_jsonl(stack, temporary_path)
            if lhotse_output:
                for record in iter_jsonl(path):
                    if str(record["id"]) not in retry:
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            else:
                with path.open(encoding="utf-8") as source:
                    for line in source:
                        fields = line.split()
                        if not fields or fields[0] not in retry:
                            stream.write(line)
        temporary_path.chmod(path.stat().st_mode)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


async def run_async(args: argparse.Namespace) -> int:
    if getattr(args, "recover_raw", False):
        return common.recover_raw(args, parse_segments, status_key=RESULT_STATUS_KEY, qwen=True)
    validate_args(args)
    output_path, raw_path, logging_path = output_paths(args)
    resume_state = common.ResumeState(args, qwen=True)
    api_key = (args.api_key or os.getenv("DASHSCOPE_API_KEY") or API_KEY).strip()
    if not api_key:
        raise ValueError("Set DASHSCOPE_API_KEY, pass --api-key, or fill in API_KEY near the top of this script.")
    import httpx
    from lhotse import CutSet

    url_map = dict(iter_rows(args.url_scp)) if args.url_scp else {}
    for url in url_map.values():
        audio_file_url(url)
    lhotse_output = output_path.name.endswith((".jsonl", ".jsonl.gz"))
    completed, retry = resume_ids(output_path, logging_path, lhotse_output) if args.resume else (set(), set())
    uploader = OssUploader(args) if args.oss_upload else None
    count, failures, successes, skipped, selected = 0, 0, 0, 0, 0
    limits = httpx.Limits(max_connections=max(4, args.concurrency * 2),
                          max_keepalive_connections=max(4, args.concurrency * 2))
    async with httpx.AsyncClient(limits=limits, follow_redirects=True) as session:
        client = FiletransClient(args, api_key, session)
        bailian_uploader = BailianUploader(args, client) if args.bailian_upload else None
        upload_slots = asyncio.Semaphore(args.upload_concurrency)
        stop_input = asyncio.Event()
        with ExitStack() as stack:
            for path in (output_path, raw_path, logging_path):
                if path:
                    path.parent.mkdir(parents=True, exist_ok=True)
            if args.resume:
                remove_retry_results(output_path, retry, lhotse_output)
                ensure_append_separator(output_path, compressed=lhotse_output and output_path.name.endswith(".gz"))
            if lhotse_output:
                writer = CutSet.open_writer(output_path, overwrite=not args.resume)
                if args.resume:
                    # Delay opening append mode until there is a new result;
                    # even an empty gzip append would create a new member.
                    stack.callback(writer.close)
                else:
                    stack.enter_context(writer)
            else:
                writer = stack.enter_context(output_path.open("a" if args.resume else "w", encoding="utf-8"))
            raw_stream = open_jsonl(stack, raw_path) if raw_path and not args.resume else None
            logging_stream = open_jsonl(stack, logging_path, append=args.resume)

            def log_event(event: dict[str, Any]) -> None:
                write_jsonl(logging_stream, {"timestamp": datetime.now(timezone.utc).isoformat(),
                                             "output_path": str(output_path.resolve()), **event})

            def make_capture(cut: Any, index: int) -> Callable[[dict[str, Any]], None]:
                def capture(event: dict[str, Any]) -> None:
                    nonlocal raw_stream
                    event = dict(event)
                    response = event.get("response")
                    if event.get("stage") == "transcription" and isinstance(response, dict):
                        if (raw_path is not None and 200 <= event.get("status_code", 0) < 300
                                and not response.get("code") and isinstance(response.get("transcripts"), list)):
                            if raw_stream is None:
                                raw_stream = open_jsonl(stack, raw_path, append=args.resume)
                            write_jsonl(raw_stream, {"cut_id": str(cut.id), "transcripts": response["transcripts"]})
                        # Audio properties and download metadata belong to service logging.
                        event["response"] = {key: value for key, value in response.items() if key != "transcripts"}
                    log_event({"cut_id": str(cut.id), "input_index": index,
                               "input_type": "lhotse" if args.cuts else "kaldi",
                               "start": cut.start, "duration": cut.duration,
                               "model": args.model, **event})
                    if event.get("stage") == "warning":
                        LOG.warning("%s: %s", cut.id, event["message"])
                return capture

            async def process(index: int, cut: Any) -> tuple[Any, list[Segment], Exception | None, str | None, Callable]:
                identity = str(cut.id)
                capture = make_capture(cut, index)
                segments: list[Segment] = []
                audio_url = None
                error = None
                try:
                    if getattr(cut, "recording", None) is None:
                        raise ValueError("Only cuts with an attached recording (MonoCut/MultiCut) are supported.")
                    if not math.isfinite(cut.duration) or not 0 < cut.duration <= 12 * 3600:
                        raise ValueError("Audio duration must be positive and at most 12 hours.")
                    if args.diarization and cut.duration > 2 * 3600:
                        capture({"stage": "warning", "message": "Diarization is recommended for audio up to two hours."})
                    if not lhotse_output and (not identity or any(c.isspace() for c in identity)):
                        raise ValueError("STM requires a nonempty cut ID without whitespace.")
                    transcription = await resume_state.reuse(client, cut, capture, parse=parse_segments)
                    if transcription is None:
                        if bailian_uploader or uploader:
                            async with upload_slots:
                                if bailian_uploader:
                                    audio_url = await bailian_uploader.upload(cut, capture)
                                else:
                                    audio_url = await asyncio.to_thread(uploader.upload, cut)
                        else:
                            if identity not in url_map:
                                raise ValueError(f"{identity}: no URL found in --url-scp.")
                            audio_url = url_map[identity]
                        transcription = await client.transcribe(audio_url, capture)
                    segments = parse_segments(transcription, cut.duration, capture=capture)
                except asyncio.CancelledError:
                    capture({"stage": "cancelled", "error": "Interrupted; submitted tasks may still be running."})
                    raise
                except Exception as exc:
                    error = exc
                    capture({"stage": "error", "error": str(exc)})
                    LOG.error("%s: %s", identity, exc)
                    if not args.continue_on_error:
                        stop_input.set()
                return cut, segments, error, audio_url, capture

            log_event({"stage": "run_start", "model": args.model, "concurrency": args.concurrency,
                       "upload_concurrency": args.upload_concurrency, "submit_rpm": args.submit_rpm,
                       "poll_qps": args.poll_qps, "bailian_upload_qps": args.bailian_upload_qps,
                       "resume": args.resume, "saved_successes": len(completed)})
            sources = islice(iter_cuts(args), args.offset, args.offset + args.limit if args.limit else None)
            sentinel = object()
            seen_ids: set[str] = set()
            pending: dict[asyncio.Task, int] = {}
            ready: dict[int, Any] = {}
            next_write = 0
            source_done = False
            try:
                while True:
                    # Keep a bounded input window and preserve parsed-output order.
                    while not source_done and not stop_input.is_set() and len(pending) + len(ready) < args.concurrency:
                        try:
                            cut = await asyncio.to_thread(next, sources, sentinel)
                            if cut is sentinel:
                                source_done = True
                                break
                            if stop_input.is_set():
                                break
                            identity = str(cut.id)
                            if identity in seen_ids:
                                raise ValueError(f"Duplicate cut ID {identity!r}.")
                            seen_ids.add(identity)
                            input_index = selected
                            selected += 1
                            if identity in completed:
                                skipped += 1
                                make_capture(cut, input_index)({"stage": "resume_skip"})
                                LOG.info("%s: skipping saved successful result", identity)
                                continue
                        except Exception as exc:
                            failures += 1
                            source_done = True
                            stop_input.set()
                            log_event({"stage": "input_error", "error": str(exc)})
                            LOG.error("Input: %s", exc)
                            break
                        task = asyncio.create_task(process(input_index, cut), name=f"filetrans:{identity}")
                        pending[task] = count
                        count += 1
                    if not pending:
                        break
                    done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        ready[pending.pop(task)] = task.result()
                    while next_write in ready:
                        cut, segments, error, audio_url, capture = ready.pop(next_write)
                        if lhotse_output and getattr(cut, "recording", None) is not None:
                            writer.write(hypothesis_cut(cut, segments, succeeded=error is None), flush=True)
                        elif not lhotse_output and error is None:
                            writer.writelines(stm_lines(str(cut.id), segments))
                            writer.flush()
                        if error is None:
                            capture({"stage": "result_saved", "status": "succeeded", "segments": len(segments)})
                        if error is None and args.cleanup_uploaded_audio and audio_url is not None:
                            cleanup_events: list[dict[str, Any]] = []
                            try:
                                await asyncio.to_thread(uploader.cleanup, audio_url, cleanup_events.append)
                            except Exception as exc:
                                error = exc
                                LOG.error("%s: results saved, but uploaded audio cleanup failed: %s", cut.id, exc)
                            for event in cleanup_events:
                                capture(event)
                            if error is not None:
                                capture({"stage": "cleanup_error", "error": str(error)})
                        if error is not None:
                            failures += 1
                            if not args.continue_on_error:
                                stop_input.set()
                        else:
                            successes += 1
                            LOG.info("%s: saved %d segments", cut.id, len(segments))
                        next_write += 1
            finally:
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
            if selected == 0 and not failures:
                log_event({"stage": "input_error", "error": "No inputs selected."})
                raise ValueError("No inputs selected; check the manifest, --offset and --limit.")
            log_event({"stage": "run_end", "inputs": count, "succeeded": successes,
                       "failed": failures, "skipped": skipped, "selected": selected})
    common.export_hyp_rttm(args, output_path)
    LOG.info("Finished: inputs=%d, succeeded=%d, failed=%d, skipped=%d, output=%s, raw=%s, logging=%s",
             count, successes, failures, skipped, output_path, raw_path, logging_path)
    return 1 if failures else 0


def run(args: argparse.Namespace) -> int:
    return asyncio.run(run_async(args))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        return run(parse_args())
    except KeyboardInterrupt:
        LOG.error("Interrupted. Completed results and raw events were flushed to disk.")
        return 130
    except Exception as exc:
        LOG.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
