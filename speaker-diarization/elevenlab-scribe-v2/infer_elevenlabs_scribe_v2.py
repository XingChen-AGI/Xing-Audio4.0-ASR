#!/usr/bin/env python3
"""Call ElevenLabs Scribe V2 concurrently with Kaldi/Lhotse input and STM/Lhotse output."""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import math
import os
import shutil
import sys
import tempfile
from contextlib import nullcontext
from dataclasses import replace
from time import monotonic
from typing import Any, Callable, Sequence
from urllib.parse import quote, urlsplit

import asr_filetrans_common as common


LOG = logging.getLogger("elevenlabs_scribe_v2")
API_KEY = ""
MODEL = "scribe_v2"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = common.make_parser(__doc__)
    # This API keeps the HTTP request open until recognition finishes.
    parser.set_defaults(request_timeout=7200, diarization=True)
    parser.add_argument("--api-key", default="", help="Overrides ELEVENLABS_API_KEY and the API_KEY placeholder.")
    parser.add_argument(
        "--base-url", default=os.getenv("ELEVENLABS_BASE_URL", ""),
        help="Scribe API base URL. Defaults to ELEVENLABS_BASE_URL.",
    )
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--segment-source", choices=("api", "words"), default="api",
                        help="Use the API segmented_json export (default), or merge words locally (legacy).")
    parser.add_argument("--zero-segment-adjust", action="store_true",
                        help="Extend zero-duration output segments to the earliest end of an enclosing "
                             "positive-duration segment; leave unmatched segments unchanged. Also applies to --recover-raw.")
    parser.add_argument("--diarization", dest="diarization", action="store_true",
                        help="Enable speaker diarization (the default).")
    parser.add_argument("--language-code", default="", help="ISO-639-1/3 language code; empty enables detection.")
    parser.add_argument("--speaker-count", type=int, help="Maximum speaker hint, 1..32.")
    parser.add_argument("--keyterms", nargs="+", help="Up to 1000 keyterms, each under 50 characters and at most 5 words.")
    parser.add_argument("--delete-remote", action="store_true",
                        help="DELETE the stored transcript (and the audio stored with it) once recognition succeeds.")
    parser.add_argument("--delete-remote-retries", type=int, default=3,
                        help="DELETE attempts before a stored transcript is left on the server.")
    return parser.parse_args(argv)


def parse_api_segments(payload: dict, duration: float, capture: Callable | None = None) -> list[common.Segment]:
    """Keep server-exported segment boundaries without merging word timestamps."""
    formats = payload.get("additional_formats")
    exports = [item for item in formats if isinstance(item, dict)
               and item.get("requested_format") == "segmented_json"] if isinstance(formats, list) else []
    if len(exports) != 1:
        raise ValueError("Expected one segmented_json export in additional_formats; ensure the relay supports "
                         "additional_formats, or explicitly use --segment-source words for local merging.")
    export = exports[0]
    content = export.get("content")
    if not isinstance(content, str):
        raise ValueError("segmented_json content must be a JSON string.")
    if export.get("is_base64_encoded", False):
        content = base64.b64decode(content, validate=True).decode("utf-8")
    data = json.loads(content)
    entries = data.get("segments") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ValueError("segmented_json content must contain a segments array or be an array.")
    if not entries and str(payload.get("text", "")).strip():
        raise ValueError("Scribe text has no segment timestamps.")
    segments = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("text"), str):
            raise ValueError("Invalid segmented_json segment: expected an object with text.")
        if not entry["text"].strip():
            continue
        start, end, speaker = entry.get("start"), entry.get("end"), entry.get("speaker_id")
        # Actual segmented_json exports contain {text, words}, with timing and
        # speaker information on the words. Keep those server-defined groups.
        words = entry.get("words")
        if isinstance(words, list) and words:
            timed = []
            speakers = set()
            for word in words:
                if not isinstance(word, dict) or word.get("start") is None or word.get("end") is None:
                    raise ValueError("segmented_json word is missing start/end timestamps.")
                checked = common.checked_segment(float(word["start"]), float(word["end"]),
                                                 word.get("speaker_id"), "", duration, capture,
                                                 allow_zero_duration=True)
                if checked is None:
                    raise ValueError("segmented_json word has negative duration.")
                timed.append(checked)
                if word.get("speaker_id") not in (None, ""):
                    speakers.add(checked.speaker)
            if start is None:
                start = min(word.start for word in timed)
            if end is None:
                end = max(word.end for word in timed)
            if speaker in (None, ""):
                if len(speakers) > 1:
                    raise ValueError("segmented_json segment contains multiple speakers without a segment speaker.")
                speaker = next(iter(speakers), None)
        if start is None or end is None:
            raise ValueError("segmented_json segment is missing start/end timestamps and timed words.")
        segment = common.checked_segment(float(start), float(end), speaker, entry["text"],
                                         duration, capture, allow_zero_duration=True)
        if segment:
            segments.append(segment)
    return segments


def parse_segments(payload: dict, duration: float, capture: Callable | None = None,
                   *, segment_gap: float = 1) -> list[common.Segment]:
    words = payload.get("words")
    if not isinstance(words, list):
        raise ValueError("Scribe response has no words array with timestamps.")
    if not words and str(payload.get("text", "")).strip():
        raise ValueError("Scribe text has no word timestamps; refusing to invent alignment.")
    segments = []
    has_spacing = any(word.get("type") == "spacing" for word in words)
    for word in words:
        text = word.get("text", "")
        if not isinstance(text, str):
            raise ValueError("Scribe word text must be a string.")
        kind = word.get("type", "word")
        if kind == "spacing":
            if segments:
                segments[-1] = replace(segments[-1], text=segments[-1].text + text)
            continue
        if kind == "audio_event":
            continue
        if kind != "word":
            raise ValueError(f"Unexpected Scribe word type: {kind!r}.")
        if not text.strip():
            continue
        segment = common.checked_segment(float(word["start"]), float(word["end"]), word.get("speaker_id"),
                                         text, duration, capture, allow_zero_duration=True)
        if segment:
            segments.append(segment)
    return common.merge_words(segments, segment_gap, explicit_spacing=has_spacing)


class MemoryFile:
    """RAM file for curl: memfd when available, otherwise a /dev/shm file."""

    def __init__(self, name: str, data: Any):
        self.fd = -1
        self._temporary_path = None
        # Python builds and container seccomp profiles may omit/block memfd.
        if hasattr(os, "memfd_create") and os.path.isdir("/proc/self/fd"):
            try:
                self.fd = os.memfd_create(name, getattr(os, "MFD_CLOEXEC", 1))
            except OSError:
                pass
        if self.fd < 0:
            try:
                self.fd, self._temporary_path = tempfile.mkstemp(prefix=name + "-", dir="/dev/shm")
            except OSError as exc:
                raise RuntimeError(
                    "Cannot create an in-memory curl file: memfd is unavailable and /dev/shm "
                    "is missing, unwritable or full. Mount a writable tmpfs at /dev/shm "
                    "in the container (and increase --shm-size if needed)."
                ) from exc
        try:
            with os.fdopen(os.dup(self.fd), "wb") as stream:
                stream.write(data)
            os.lseek(self.fd, 0, os.SEEK_SET)
        except BaseException:
            self.close()
            raise

    @property
    def path(self) -> str:
        return self._temporary_path or f"/proc/self/fd/{self.fd}"

    def close(self) -> None:
        try:
            if self.fd >= 0:
                os.close(self.fd)
                self.fd = -1
        finally:
            if self._temporary_path is not None:
                os.unlink(self._temporary_path)
                self._temporary_path = None


class ScribeClient(common.BaseClient):
    status_key = "elevenlabs_scribe_v2"
    min_audio_seconds = 0.1
    max_audio_seconds = math.inf
    max_file_bytes = 5_000_000_000 - 1

    @staticmethod
    def validate_audio_url(value: str) -> str:
        common.public_url(value)
        if urlsplit(value).scheme != "https":
            raise ValueError("Scribe --url-scp entries must be HTTPS audio URLs.")
        return value

    @staticmethod
    def validate_args(args: argparse.Namespace) -> None:
        if not (args.api_key or os.getenv("ELEVENLABS_API_KEY") or API_KEY).strip():
            raise ValueError("Set ELEVENLABS_API_KEY, --api-key or API_KEY in the script.")
        if not args.base_url:
            raise ValueError("Set ELEVENLABS_BASE_URL or pass --base-url.")
        common.public_url(args.base_url)
        if not shutil.which("curl"):
            raise ValueError("curl is required on PATH.")
        probe = MemoryFile("scribe-probe", b"")
        probe.close()
        key = (args.api_key or os.getenv("ELEVENLABS_API_KEY") or API_KEY).strip()
        if "\r" in key or "\n" in key:
            raise ValueError("API key must not contain newlines.")
        if args.speaker_count is not None and (not args.diarization or not 1 <= args.speaker_count <= 32):
            raise ValueError("--speaker-count requires diarization and a value in 1..32.")
        if args.keyterms and (len(args.keyterms) > 1000 or any(
                not term.strip() or len(term) >= 50 or len(term.split()) > 5 or any(c in term for c in '<>{}[]\\')
                for term in args.keyterms)):
            raise ValueError("Invalid --keyterms: at most 1000 nonempty terms, each under 50 characters and at most 5 words, without <>{}[]\\.")
        if args.delete_remote_retries < 1:
            raise ValueError("--delete-remote-retries must be a positive integer.")

    def __init__(self, args: argparse.Namespace, session: Any):
        super().__init__(args, session)
        base = args.base_url.rstrip("/")
        self.base = base if base.endswith("/v1") else base + "/v1"
        self.key = (args.api_key or os.getenv("ELEVENLABS_API_KEY") or API_KEY).strip()
        self.delete_remote = args.delete_remote
        self.delete_retries = args.delete_remote_retries

    async def auth_headers(self) -> dict[str, str]:
        return {"xi-api-key": self.key}

    async def curl_submit(self, fields: list[tuple[str, str]], audio: MemoryFile | None,
                          capture: Callable, deadline: float) -> dict:
        await self.submit_limiter.acquire(deadline)
        timeout = min(self.args.request_timeout, deadline - monotonic())
        if timeout <= 0:
            raise TimeoutError("Task timeout before curl submission.")
        url = self.base + "/speech-to-text"
        # Use a separate inherited RAM file so the API key is not exposed in argv.
        header = MemoryFile("scribe-header", f"xi-api-key:{self.key}\n".encode())
        process = None
        try:
            command = ["curl", "--disable", "--silent", "--show-error", "--request", "POST", url,
                       "--header", "@" + header.path, "--max-time", str(timeout),
                       "--write-out", "\n%{http_code}"]
            for name, value in fields:
                command.extend(["--form-string", f"{name}={value}"])
            descriptors = [header.fd]
            if audio is not None:
                command.extend(["--form", f"file=@{audio.path};filename=audio.wav;type=audio/wav"])
                descriptors.append(audio.fd)
            async with asyncio.timeout(timeout):
                process = await asyncio.create_subprocess_exec(
                    *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    pass_fds=tuple(descriptors),
                )
                stdout, stderr = await process.communicate()
            if process.returncode:
                message = stderr.decode("utf-8", errors="replace").replace(self.key, "[REDACTED]")[:1000]
                raise RuntimeError(f"curl failed (exit {process.returncode}): {message}")
            body, separator, status = stdout.rpartition(b"\n")
            if not separator or len(status) != 3 or not status.isdigit():
                raise ValueError("curl returned no HTTP status trailer.")
            status_code = int(status)
            try:
                payload = json.loads(body)
            except (ValueError, UnicodeDecodeError) as exc:
                capture({"stage": "submit", "method": "POST", "url": url, "status_code": status_code})
                raise ValueError(f"curl returned non-JSON response (HTTP {status_code}).") from exc
            capture({"stage": "submit", "method": "POST", "url": url, "attempt": 1,
                     "status_code": status_code, "response": common.service_payload(payload)})
            if not 200 <= status_code < 300:
                raise RuntimeError(f"submit: HTTP {status_code}")
            if not isinstance(payload, dict):
                raise ValueError("curl response must be a JSON object.")
            return payload
        finally:
            if process is not None and process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.communicate()
            header.close()

    async def transcribe(self, cut: Any, audio_url: str | None, capture: Callable) -> dict:
        # Use the supplied relay contract plus diarize, enabled by default.
        # Other legacy options are passed only when explicitly requested.
        parameters = {"model_id": self.args.model}
        if self.args.diarization is not None:
            parameters["diarize"] = str(self.args.diarization).lower()
        if self.args.language_code:
            parameters["language_code"] = self.args.language_code
        if self.args.speaker_count is not None:
            parameters["num_speakers"] = str(self.args.speaker_count)
        if audio_url is not None:
            parameters["source_url"] = self.validate_audio_url(audio_url)
        fields = list(parameters.items())
        if self.args.segment_source == "api":
            formats = [{"format": "segmented_json", "include_speakers": True,
                        "include_timestamps": True,
                        "segment_on_silence_longer_than_s": self.args.segment_gap}]
            parameters["additional_formats"] = json.dumps(formats)
            fields.append(("additional_formats", parameters["additional_formats"]))
        fields.extend(("keyterms", term) for term in (self.args.keyterms or []))
        log_parameters = dict(parameters)
        if self.args.keyterms:
            log_parameters["keyterms"] = self.args.keyterms
        deadline = monotonic() + self.args.task_timeout
        # Bound RAM-file lifetime, including the time curl waits for recognition.
        async with asyncio.timeout(self.args.task_timeout):
            async with self.upload_slots if audio_url is None else nullcontext():
                audio = None
                try:
                    if audio_url is None:
                        buffer = await self.encode(cut)
                        try:
                            log_parameters.update(file="audio.wav", file_size_bytes=buffer.getbuffer().nbytes)
                            audio = MemoryFile("scribe-audio", buffer.getbuffer())
                        finally:
                            buffer.close()
                    capture({"stage": "request", "request": log_parameters})
                    result = await self.curl_submit(fields, audio, capture, deadline)
                finally:
                    if audio is not None:
                        audio.close()
        if self.args.segment_source == "words" and not isinstance(result.get("words"), list):
            raise RuntimeError("Scribe relay did not return a transcript with a words array.")
        transcription = self.recognition(result, capture)
        if self.delete_remote:
            # Legacy opt-in cleanup; requires the relay to support DELETE.
            await self.delete_stored_transcript(transcription, capture, deadline)
        return transcription

    async def delete_stored_transcript(self, payload: dict, capture: Callable, deadline: float) -> None:
        """DELETE /v1/speech-to-text/transcripts/{id} so the uploaded audio is not retained."""
        import httpx

        identity = payload.get("transcription_id")
        if not isinstance(identity, str) or not identity.strip():
            capture({"stage": "remote_delete", "status": "skipped", "reason": "response has no transcription_id"})
            LOG.warning("No transcription_id in the response; the stored audio was left untouched.")
            return
        identity = identity.strip()
        url = f"{self.base}/speech-to-text/transcripts/{quote(identity, safe='')}"
        delay = 1.0
        for attempt in range(1, self.delete_retries + 1):
            remaining = deadline - monotonic()
            if remaining <= 0:
                capture({"stage": "remote_delete", "status": "timeout", "attempt": attempt,
                         "transcription_id": identity})
                LOG.warning("%s: task timeout before the stored transcript could be deleted.", identity)
                return
            timeout = min(self.args.request_timeout, remaining)
            try:
                async with asyncio.timeout(timeout):
                    response = await self.session.request("DELETE", url, timeout=timeout,
                                                          headers=await self.auth_headers())
            except (httpx.RequestError, TimeoutError) as exc:
                capture({"stage": "remote_delete", "status": "error", "attempt": attempt,
                         "transcription_id": identity, "network_error": str(exc)})
            else:
                if 200 <= response.status_code < 300 or response.status_code == 404:
                    # 404 means another attempt already deleted it; deletion is idempotent.
                    capture({"stage": "remote_delete", "status": "deleted", "attempt": attempt,
                             "status_code": response.status_code, "transcription_id": identity})
                    return
                body = response.text[:500]
                capture({"stage": "remote_delete", "status": "error", "attempt": attempt,
                         "status_code": response.status_code, "transcription_id": identity, "response": body})
                if response.status_code != 429 and response.status_code < 500:
                    LOG.warning("%s: HTTP %s while deleting the stored transcript; keep it manually: %s",
                                identity, response.status_code, body)
                    return
                try:
                    retry_after = float(response.headers.get("Retry-After", 0))
                except ValueError:
                    retry_after = 0
                if math.isfinite(retry_after):
                    delay = max(delay, retry_after)
            if attempt < self.delete_retries:
                await asyncio.sleep(min(delay, 30, max(0.0, deadline - monotonic())))
                delay = min(delay * 2, 30)
        LOG.warning("%s: stored transcript still exists after %d delete attempts; delete it manually.",
                    identity, self.delete_retries)

    def parse_segments(self, payload: dict, duration: float, capture: Callable | None = None) -> list[common.Segment]:
        if self.args.segment_source == "api":
            segments = parse_api_segments(payload, duration, capture)
        else:
            segments = parse_segments(payload, duration, capture, segment_gap=self.args.segment_gap)
        if self.args.zero_segment_adjust:
            # Use only original positive-duration segments, across speaker labels.
            # Half-open intervals allow a segment beginning at the same point to
            # provide coverage, but not one that has already ended there.
            enclosing = [segment for segment in segments if segment.end > segment.start]
            segments = [
                replace(segment, end=min(
                    (other.end for other in enclosing if other.start <= segment.start < other.end),
                    default=segment.end,
                )) if segment.end == segment.start else segment
                for segment in segments
            ]
        return segments


def run(args: argparse.Namespace) -> int:
    return asyncio.run(common.run_async(args, ScribeClient))


if __name__ == "__main__":
    sys.exit(common.main_for(parse_args, ScribeClient))
