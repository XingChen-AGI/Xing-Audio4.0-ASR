"""Shared I/O and bounded asynchronous execution for the new cloud ASR scripts.

Existing Qwen and MOSS scripts remain independent and unchanged.
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import io
import json
import logging
import math
import os
import re
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from time import monotonic
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import urlsplit

LOG = logging.getLogger("cloud_asr_filetrans")


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    speaker: str
    text: str
    chunk_index: int | None = None


def make_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cuts", type=Path, help="Lhotse cuts.jsonl[.gz].")
    source.add_argument("--wav-scp", type=Path, help="Kaldi '<id> <local-audio-path>' rows; no pipes.")
    audio = parser.add_mutually_exclusive_group()
    audio.add_argument("--url-scp", type=Path, help="'<id> <exact-cut-audio-URI>' rows; see provider README.")
    audio.add_argument("--upload", action="store_true", help="Upload local cuts (the default without --url-scp).")
    parser.add_argument("--output", type=Path, help=".jsonl[.gz]: Lhotse; other suffixes: six-column STM.")
    parser.add_argument("--rttm", action="store_true", help="Also save Kaldi RTTM to hyp.rttm beside --output (cut IDs, relative times, channel 1).")
    parser.add_argument("--raw", nargs="?", const="AUTO", help="Recognition JSONL[.gz]; defaults to raw.jsonl beside output.")
    parser.add_argument("--recover-raw", action="store_true", help="Offline: read --raw (default raw.jsonl), atomically replace output; never overwrite raw/logs or call API.")
    parser.add_argument("--logging", type=Path, help="Service JSONL[.gz]; defaults to logging.jsonl beside output.")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--upload-concurrency", type=int, default=2, help="Maximum simultaneous local WAV buffers/uploads.")
    parser.add_argument("--max-upload-mb", type=float, default=512, help="Local encoded WAV limit in MiB.")
    parser.add_argument("--submit-rpm", type=float, default=60)
    parser.add_argument("--poll-qps", type=float, default=10)
    parser.add_argument("--poll-interval", type=float, default=3)
    parser.add_argument("--task-timeout", type=float, default=7200)
    parser.add_argument("--request-timeout", type=float, default=120)
    parser.add_argument("--get-retries", type=int, default=3, help="GET retries for network errors/429/5xx; POST is never retried.")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--audio-root", type=Path)
    parser.add_argument("--mono-mode", choices=["first", "mixdown"], default="first")
    parser.add_argument("--no-diarization", dest="diarization", action="store_false")
    parser.add_argument("--segment-gap", type=float, default=1, help="Split word-derived turns at longer pauses, in seconds.")
    parser.add_argument("--continue-on-error", action="store_true")
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--resume", action="store_true", help="Skip saved successes, retry failures and append raw/logs.")
    existing.add_argument("--overwrite", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    for name in ("poll_interval", "task_timeout", "request_timeout", "submit_rpm", "poll_qps", "max_upload_mb"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive and finite.")
    if args.concurrency < 1 or args.upload_concurrency < 1:
        raise ValueError("--concurrency and --upload-concurrency must be positive integers.")
    if min(args.offset, args.limit, args.get_retries) < 0:
        raise ValueError("--offset, --limit and --get-retries must be nonnegative.")
    if not math.isfinite(args.segment_gap) or args.segment_gap < 0:
        raise ValueError("--segment-gap must be nonnegative and finite.")


def service_payload(value: Any) -> Any:
    """Remove recognition content from service logs, at any nesting depth."""
    excluded = {"text", "transcript", "transcripts", "words", "segments", "results", "nBest",
                "recognizedPhrases", "combinedRecognizedPhrases", "vttCaptions", "srtCaptions",
                "additional_formats"}
    if isinstance(value, dict):
        return {key: service_payload(item) for key, item in value.items() if key not in excluded}
    if isinstance(value, list):
        return [service_payload(item) for item in value]
    return value


class BaseClient:
    preserve_output_order = True
    status_key: str
    max_audio_seconds = 8 * 3600
    min_audio_seconds = 0
    max_file_bytes = 2 * 1024**3

    def __init__(self, args: argparse.Namespace, session: Any):
        self.args, self.session = args, session
        self.submit_limiter = RequestRateLimiter(args.submit_rpm / 60)
        self.poll_limiter = RequestRateLimiter(args.poll_qps)
        self.upload_slots = asyncio.Semaphore(args.upload_concurrency)

    async def initialize(self) -> None:
        pass

    @staticmethod
    def validate_args(args: argparse.Namespace) -> None:
        pass

    @staticmethod
    def validate_audio_url(value: str) -> str:
        return public_url(value)

    def validate_cut(self, cut: Any) -> None:
        if not math.isfinite(cut.duration) or not self.min_audio_seconds <= cut.duration <= self.max_audio_seconds or cut.duration <= 0:
            raise ValueError(f"Audio duration must be positive and in [{self.min_audio_seconds}, {self.max_audio_seconds}] seconds.")

    async def auth_headers(self) -> dict[str, str]:
        return {}

    async def request(self, method: str, url: str, *, stage: str, capture: Callable,
                      deadline: float | None = None, auth: bool = False,
                      json_response: bool = True, headers: dict | None = None, **kwargs: Any) -> dict:
        import httpx

        attempts = self.args.get_retries + 1 if method == "GET" else 1
        for attempt in range(attempts):
            if stage in ("submit", "poll", "files", "transcription"):
                await (self.submit_limiter if stage == "submit" else self.poll_limiter).acquire(deadline)
            timeout = self.args.request_timeout
            if deadline is not None:
                timeout = min(timeout, deadline - monotonic())
                if timeout <= 0:
                    raise TimeoutError(f"Task timeout during {stage}; submitted tasks may still be running.")
            delay = min(2.0**attempt, 10)
            try:
                async with asyncio.timeout(timeout):
                    request_headers = {**(await self.auth_headers() if auth else {}), **(headers or {})}
                    request_timeout = httpx.Timeout(
                        timeout, connect=min(timeout, getattr(self, "connect_timeout", timeout)))
                    response = await self.session.request(
                        method, url, headers=request_headers, timeout=request_timeout, **kwargs)
            except (httpx.RequestError, TimeoutError) as exc:
                capture({"stage": stage, "method": method, "url": url, "attempt": attempt + 1, "network_error": str(exc)})
                if attempt + 1 == attempts:
                    raise
            else:
                try:
                    payload = response.json() if json_response or response.content else {}
                except ValueError:
                    payload = {"body": response.text} if json_response else {}
                visible = service_payload(payload)
                capture({"stage": stage, "method": method, "url": str(response.url), "attempt": attempt + 1,
                         "status_code": response.status_code, "response": visible})
                if 200 <= response.status_code < 300:
                    if not isinstance(payload, dict) or (json_response and "body" in payload):
                        raise ValueError(f"{stage}: expected a JSON object.")
                    return payload
                if (response.status_code != 429 and response.status_code < 500) or attempt + 1 == attempts:
                    error_type = RemoteTaskFailed if stage in ("poll", "files", "download") and response.status_code in (404, 410) else RuntimeError
                    raise error_type(f"{stage}: HTTP {response.status_code}: {visible}")
                try:
                    retry_after = float(response.headers.get("Retry-After", 0))
                    if math.isfinite(retry_after):
                        delay = max(delay, retry_after)
                except ValueError:
                    pass
            if deadline is not None:
                delay = min(delay, max(0, deadline - monotonic()))
            await asyncio.sleep(delay)
        raise RuntimeError(f"{stage}: exhausted requests.")

    async def encode(self, cut: Any) -> io.BytesIO:
        return await asyncio.to_thread(encode_cut_wav, cut, self.args.mono_mode,
                                       min(self.max_file_bytes, int(self.args.max_upload_mb * 1024**2)))

    def recognition(self, payload: dict, capture: Callable) -> dict:
        capture({"stage": "transcription", "status_code": 200, "response": payload})
        return payload

    async def pause(self, deadline: float) -> None:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Task timeout; it may still be running on the server.")
        await asyncio.sleep(min(self.args.poll_interval, remaining))


def checked_segment(start: float, end: float, speaker: Any, text: str, duration: float,
                    capture: Callable | None = None, *, allow_zero_duration: bool = False) -> Segment | None:
    if not math.isfinite(start) or not math.isfinite(end):
        raise ValueError(f"Invalid timestamps: {start}, {end}.")
    if end < start or (end == start and not allow_zero_duration):
        message = f"Skipping segment with nonpositive duration: {start}, {end}."
        if capture:
            capture({"stage": "warning", "reason": "nonpositive_segment_duration", "message": message, "start": start, "end": end})
        else:
            LOG.warning("%s", message)
        return None
    if start < -0.05 or end > duration + 0.05:
        raise ValueError(f"Segment [{start}, {end}] is outside cut duration {duration}; URI audio must match the exact cut.")
    start, end = max(0, start), min(duration, end)
    if end < start or (end == start and not allow_zero_duration):
        raise ValueError("Segment has no overlap with the input cut.")
    label = "S00" if speaker is None or speaker == "" else str(speaker)
    if label.isdecimal():
        label = f"S{int(label):02d}"
    return Segment(start, end, label, text)


def merge_words(words: list[Segment], gap: float, *, explicit_spacing: bool = False) -> list[Segment]:
    """Group adjacent words into speaker turns using their actual timestamps."""
    groups: list[list[Segment]] = []
    for word in sorted(words, key=lambda item: (item.start, item.end)):
        if groups and groups[-1][-1].speaker == word.speaker and 0 <= word.start - groups[-1][-1].end <= gap:
            groups[-1].append(word)
        else:
            groups.append([word])
    segments = []
    for group in groups:
        text = ("" if explicit_spacing else " ").join(word.text for word in group).strip()
        if not explicit_spacing:
            text = re.sub(r"\s+([,.;:!?，。！？、；：])", r"\1", text)
            text = re.sub(r"(?<=[\u3400-\u9fff]) (?=[\u3400-\u9fff])", "", text)
        segments.append(Segment(group[0].start, max(word.end for word in group), group[0].speaker, text))
    return segments


def main_for(parse_args: Callable, client_type: type[BaseClient]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        return asyncio.run(run_async(parse_args(), client_type))
    except KeyboardInterrupt:
        LOG.error("Interrupted. Persisted results and logs were flushed.")
        return 130
    except Exception as exc:
        LOG.error("%s", exc)
        return 1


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


def export_hyp_rttm(args: argparse.Namespace, output: Path) -> None:
    """Rebuild the sidecar from all saved results, including resumed successes."""
    if not getattr(args, "rttm", False):
        return
    import export_cuts_to_rttm as rttm

    target = output.parent / "hyp.rttm"
    if output.name.endswith((".jsonl", ".jsonl.gz")):
        rttm.run(argparse.Namespace(input=output, output=target, overwrite=True,
                                    id_field="cut", channel=1, default_speaker="S00"))
    else:
        temporary = None
        try:
            with output.open(encoding="utf-8") as source, tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n", dir=target.parent,
                prefix=".hyp.rttm.", suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                for number, line in enumerate(source, 1):
                    if not line.strip() or line.startswith(";;"):
                        continue
                    fields = line.split(maxsplit=5)
                    if len(fields) < 5:
                        raise ValueError(f"{output}:{number}: invalid STM row.")
                    identity, _, speaker, start, end = fields[:5]
                    onset, endpoint = float(start), float(end)
                    if not math.isfinite(onset) or not math.isfinite(endpoint) or onset < 0:
                        raise ValueError(f"{output}:{number}: invalid STM timestamps.")
                    duration = round(endpoint - onset, 6)
                    if duration <= 0:
                        LOG.warning("%s:%d: skipping nonpositive RTTM duration.", output, number)
                        continue
                    stream.write(f"SPEAKER {identity} 1 {onset:.6f} {duration:.6f} "
                                 f"<NA> <NA> {speaker} <NA> <NA>\n")
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    LOG.info("RTTM saved to %s", target)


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


def encode_cut_wav(cut: Any, mono_mode: str, max_bytes: int | None) -> io.BytesIO:
    import numpy as np
    import soundfile as sf

    audio = np.asarray(cut.load_audio(), dtype=np.float32)
    if audio.ndim != 2 or not audio.shape[0] or not audio.shape[1]:
        raise ValueError(f"{cut.id}: expected nonempty [channels, samples] audio.")
    mono = audio.mean(axis=0) if mono_mode == "mixdown" else audio[0]
    if not np.isfinite(mono).all():
        raise ValueError(f"{cut.id}: audio contains NaN/Inf.")
    if max_bytes is not None and mono.size * 2 + 44 > max_bytes:
        raise ValueError(f"{cut.id}: PCM16 WAV exceeds the {max_bytes / 1024**2:g} MiB upload limit.")
    buffer = io.BytesIO()
    sf.write(buffer, mono, cut.sampling_rate, format="WAV", subtype="PCM_16")
    if max_bytes is not None and buffer.tell() > max_bytes:
        raise ValueError(f"{cut.id}: encoded WAV exceeds the upload limit.")
    buffer.seek(0)
    return buffer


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


def hypothesis_cut(cut: Any, segments: list[Segment], succeeded: bool = True, *, status_key: str) -> Any:
    from lhotse import SupervisionSegment
    from lhotse.utils import fastcopy

    supervisions = [SupervisionSegment(
        id=f"{cut.id}-hyp-{index:04d}" + (f"-chunk{segment.chunk_index}" if segment.chunk_index is not None else ""),
        recording_id=cut.recording_id,
        start=segment.start, duration=segment.end - segment.start,
        channel=cut.channel, text=segment.text, speaker=segment.speaker,
    ) for index, segment in enumerate(segments)]
    custom = dict(cut.custom or {})
    custom[status_key] = {"status": "succeeded" if succeeded else "failed"}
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


def resume_ids(output: Path, service_log: Path, lhotse_output: bool, *, status_key: str) -> tuple[set[str], set[str]]:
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
            marker = (record.get("custom") or {}).get(status_key, {})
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
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".cloud-asr-resume-", suffix=suffix, delete=False) as temporary:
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


async def run_async(args: argparse.Namespace, client_type: type[BaseClient]) -> int:
    if getattr(args, "recover_raw", False):
        # Parsing only: do not construct authenticated clients or initialize SDKs.
        client = object.__new__(client_type)
        client.args = args
        return recover_raw(args, client.parse_segments, status_key=client_type.status_key)
    validate_args(args)
    client_type.validate_args(args)
    output_path, raw_path, logging_path = output_paths(args)
    resume_state = ResumeState(args) if client_type.status_key != "doubao_asr_filetrans" else None
    import httpx
    from lhotse import CutSet

    url_map = dict(iter_rows(args.url_scp)) if args.url_scp else {}
    for url in url_map.values():
        client_type.validate_audio_url(url)
    lhotse_output = output_path.name.endswith((".jsonl", ".jsonl.gz"))
    completed, retry = resume_ids(output_path, logging_path, lhotse_output, status_key=client_type.status_key) if args.resume else (set(), set())
    count, failures, successes, skipped, selected = 0, 0, 0, 0, 0
    limits = httpx.Limits(max_connections=max(4, args.concurrency * 2),
                          max_keepalive_connections=max(4, args.concurrency * 2))
    async with httpx.AsyncClient(limits=limits, follow_redirects=False,
                                 trust_env=getattr(client_type, "trust_env", True)) as session:
        client = client_type(args, session)
        client.resume_state = resume_state
        await client.initialize()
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
                        if raw_path is not None and 200 <= event.get("status_code", 0) < 300:
                            if raw_stream is None:
                                raw_stream = open_jsonl(stack, raw_path, append=args.resume)
                            write_jsonl(raw_stream, {"cut_id": str(cut.id), "transcripts": [response]})
                        event["response"] = service_payload(response)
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
                    client.validate_cut(cut)
                    if not lhotse_output and (not identity or any(c.isspace() for c in identity)):
                        raise ValueError("STM requires a nonempty cut ID without whitespace.")
                    if args.url_scp:
                        if identity not in url_map:
                            raise ValueError(f"{identity}: no URL found in --url-scp.")
                        audio_url = url_map[identity]
                    transcription = await resume_state.reuse(client, cut, capture) if resume_state else None
                    if transcription is None:
                        transcription = await client.transcribe(cut, audio_url, capture)
                    segments = client.parse_segments(transcription, cut.duration, capture=capture)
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
                       "poll_qps": args.poll_qps, "audio_source": "url" if args.url_scp else "upload",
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
                    # Keep a bounded input window. Clients may opt into completion
                    # order to avoid slow earlier requests blocking slot reuse.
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
                        task = asyncio.create_task(process(input_index, cut), name=f"{client_type.status_key}:{identity}")
                        pending[task] = count
                        count += 1
                    if not pending:
                        break
                    done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        ready[pending.pop(task)] = task.result()
                    while ready and (not client.preserve_output_order or next_write in ready):
                        write_index = next_write if client.preserve_output_order else next(iter(ready))
                        cut, segments, error, audio_url, capture = ready.pop(write_index)
                        if lhotse_output and getattr(cut, "recording", None) is not None:
                            writer.write(hypothesis_cut(cut, segments, succeeded=error is None, status_key=client_type.status_key), flush=True)
                        elif not lhotse_output and error is None:
                            writer.writelines(stm_lines(str(cut.id), segments))
                            writer.flush()
                        if error is None:
                            capture({"stage": "result_saved", "status": "succeeded", "segments": len(segments)})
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
    export_hyp_rttm(args, output_path)
    LOG.info("Finished: inputs=%d, succeeded=%d, failed=%d, skipped=%d, output=%s, raw=%s, logging=%s",
             count, successes, failures, skipped, output_path, raw_path, logging_path)
    return 1 if failures else 0


def recover_raw(args: argparse.Namespace, parse_segments: Callable, *, status_key: str,
                qwen: bool = False) -> int:
    """Offline rebuild, with raw/logs read-only and atomic replacement on success."""
    from lhotse import CutSet

    if args.resume:
        raise ValueError("--recover-raw cannot be combined with --resume.")
    if min(args.offset, args.limit) < 0:
        raise ValueError("--offset and --limit must be nonnegative.")
    # Only reuse path validation, never the normal overwrite/open-writer workflow.
    paths_args = argparse.Namespace(**vars(args))
    paths_args.raw = args.raw or "AUTO"
    paths_args.overwrite = True
    output, raw, _ = output_paths(paths_args)
    records: dict[str, dict] = {}
    chunks: dict[str, dict[int, dict]] = {}
    failures = 0
    invalid_records: dict[str, str] = {}

    def report_error(message: str) -> None:
        nonlocal failures
        if not args.continue_on_error:
            raise ValueError(message)
        failures += 1
        LOG.error("%s", message)

    opener = gzip.open if raw.name.endswith(".gz") else open
    with opener(raw, "rt", encoding="utf-8") as raw_stream:
        for number, line in enumerate(raw_stream, 1):
            if not line.strip():
                continue
            identity = None
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Raw record must be an object.")
                if "cut_id" in row:
                    identity = str(row["cut_id"])
                    invalid_records.pop(identity, None)
                if "cut_id" not in row or not isinstance(row.get("transcripts"), list):
                    raise ValueError("Raw records require cut_id and transcripts array.")
                identity = str(row["cut_id"])
                if qwen:
                    records[identity] = {"transcripts": row["transcripts"]}
                    continue
                if len(row["transcripts"]) != 1 or not isinstance(row["transcripts"][0], dict):
                    raise ValueError(f"{identity}: expected exactly one provider response in transcripts.")
                payload = row["transcripts"][0]
                if status_key in {"openrouter_gemini_35_transcribe", "vertex_gemini_35_transcribe"} and "chunk_index" in payload:
                    chunks.setdefault(identity, {})[int(payload["chunk_index"])] = payload
                    records.pop(identity, None)
                else:
                    records[identity] = payload
                    chunks.pop(identity, None)
            except (ValueError, TypeError, KeyError) as exc:
                if identity is not None:
                    records.pop(identity, None)
                    chunks.pop(identity, None)
                    invalid_records[identity] = str(exc)
                report_error(f"{raw}:{number}: {exc}")
    output.parent.mkdir(parents=True, exist_ok=True)
    lhotse_output = output.name.endswith((".jsonl", ".jsonl.gz"))
    suffix = ".jsonl.gz" if output.name.endswith(".jsonl.gz") else ".jsonl" if lhotse_output else ".stm"
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".recover-raw-", suffix=suffix, delete=False) as stream:
        temporary = Path(stream.name)
    count = 0
    try:
        with ExitStack() as stack:
            writer = stack.enter_context(CutSet.open_writer(temporary, overwrite=True)) if lhotse_output else stack.enter_context(temporary.open("w", encoding="utf-8"))
            seen = set()
            for cut in islice(iter_cuts(args), args.offset, args.offset + args.limit if args.limit else None):
                identity = str(cut.id)
                if identity in seen:
                    raise ValueError(f"Duplicate cut ID {identity!r}.")
                seen.add(identity)
                try:
                    if identity in invalid_records:
                        raise ValueError(f"invalid raw response: {invalid_records[identity]}")
                    if identity in chunks:
                        parts = chunks[identity]
                        total = parts[min(parts)]["num_chunks"]
                        if set(parts) != set(range(total)) or any(p["num_chunks"] != total for p in parts.values()):
                            raise ValueError(f"{identity}: incomplete or inconsistent raw chunks.")
                        end = 0.0
                        for index in range(total):
                            part = parts[index]
                            if abs(part["chunk_start"] - end) > 0.05 or part["chunk_duration"] <= 0:
                                raise ValueError(f"{identity}: invalid chunk coverage.")
                            end = part["chunk_start"] + part["chunk_duration"]
                        if abs(end - cut.duration) > 0.05:
                            raise ValueError(f"{identity}: raw chunks do not cover the cut.")
                        payload = {"chunks": [parts[index] for index in range(total)]}
                    elif identity in records:
                        payload = records[identity]
                    else:
                        raise ValueError("no raw response")
                    segments = [Segment(s.start, s.end, s.speaker, s.text, getattr(s, "chunk_index", None))
                                for s in parse_segments(payload, cut.duration)]
                    recovered = hypothesis_cut(cut, segments, status_key=status_key) if lhotse_output else list(stm_lines(identity, segments))
                except Exception as exc:
                    report_error(f"{identity}: {exc}")
                    continue
                # Disk/write failures are fatal; never publish a partially written cut.
                if lhotse_output:
                    writer.write(recovered)
                else:
                    writer.writelines(recovered)
                count += 1
        if not count:
            if failures:
                LOG.error("No inputs recovered (%d errors); original output left unchanged.", failures)
                return 1
            raise ValueError("No inputs selected; original output left unchanged.")
        if output.exists():
            temporary.chmod(output.stat().st_mode)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    export_hyp_rttm(args, output)
    LOG.info("Recovered %d inputs from %s into %s (%d errors); raw and service logs unchanged.", count, raw, output, failures)
    return 1 if failures else 0


class RemoteTaskFailed(RuntimeError):
    """A remote task is absent/expired or explicitly terminally failed."""


class ResumeState:
    """Read-only resume index: raw first, distinct historical tasks second."""

    def __init__(self, args: argparse.Namespace, *, qwen: bool = False):
        self.raw: dict[str, list[dict]] = {}
        self.tasks: dict[str, list[dict]] = {}
        self.partial_chunks: dict[str, dict[int, dict]] = {}
        self.qwen = qwen
        if not args.resume:
            return
        output, raw, log = output_paths(args)
        raw = raw or output.parent / "raw.jsonl"
        if raw.exists():
            chunked = self.partial_chunks
            for row in iter_jsonl(raw):
                identity = str(row.get("cut_id", ""))
                values = row.get("transcripts")
                if not isinstance(values, list):
                    continue
                if qwen:
                    self.raw.setdefault(identity, []).append({"transcripts": values})
                    continue
                for value in values:
                    if not isinstance(value, dict):
                        continue
                    if all(key in value for key in ("chunk_index", "num_chunks", "transcript")):
                        chunked.setdefault(identity, {})[value["chunk_index"]] = value
                    else:
                        self.raw.setdefault(identity, []).append(value)
            for identity, parts in chunked.items():
                total = next(iter(parts.values()))["num_chunks"]
                if isinstance(total, int) and set(parts) == set(range(total)):
                    self.raw.setdefault(identity, []).append({"chunks": [parts[i] for i in range(total)]})
        if not log.exists():
            return
        requests = {}
        for event in iter_jsonl(log):
            if event.get("output_path", str(output.resolve())) != str(output.resolve()) or "cut_id" not in event:
                continue
            identity = str(event["cut_id"])
            if event.get("stage") == "request":
                requests[identity] = event
            if event.get("stage") == "poll":
                response = event.get("response") or {}
                failed = (event.get("status_code") in (404, 410)
                          or response.get("status") in ("Failed", "FAILED")
                          or response.get("output", {}).get("task_status") in ("FAILED", "CANCELED", "UNKNOWN")
                          or (response.get("done") is True and bool(response.get("error"))))
                if failed:
                    for task in self.tasks.get(identity, []):
                        saved = task["response"]
                        task_id = saved.get("name") or saved.get("self") or saved.get("output", {}).get("task_id")
                        if task_id and urlsplit(event.get("url", "")).path.rstrip("/").endswith(urlsplit(str(task_id)).path):
                            task["failed"] = True
                continue
            if event.get("stage") != "submit" or not 200 <= event.get("status_code", 0) < 300:
                continue
            response = event.get("response")
            if not isinstance(response, dict):
                continue
            task = {"response": response, "request_event": requests.get(identity, {}), "submit_url": event.get("url", "")}
            self.tasks.setdefault(identity, []).append(task)

    def find_raw(self, cut: Any, parse: Callable, capture: Callable) -> dict | None:
        for payload in reversed(self.raw.get(str(cut.id), [])):
            try:
                if "chunks" in payload:
                    end = 0.0
                    for chunk in payload["chunks"]:
                        if abs(chunk["chunk_start"] - end) > .05 or chunk["chunk_duration"] <= 0:
                            raise ValueError("Invalid raw chunk coverage")
                        end += chunk["chunk_duration"]
                    if abs(end - cut.duration) > .05:
                        raise ValueError("Incomplete raw chunk coverage")
                parse(payload, cut.duration)
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            capture({"stage": "raw_reuse"})
            return payload
        return None

    async def reuse(self, client: Any, cut: Any, capture: Callable, *, parse: Callable | None = None) -> dict | None:
        payload = self.find_raw(cut, parse or client.parse_segments, capture)
        if payload is not None:
            return payload
        if not hasattr(client, "resume_task"):
            return None
        seen = set()
        for task in reversed(self.tasks.get(str(cut.id), [])):
            response = task["response"]
            task_id = response.get("name") or response.get("self") or response.get("output", {}).get("task_id")
            if not task_id or task_id in seen:
                continue
            seen.add(task_id)
            if task.get("failed"):
                continue
            event = task["request_event"]
            if any(key in event and event[key] != getattr(cut, key, None) for key in ("start", "duration")):
                raise ValueError(f"{cut.id}: saved task cut timing differs from current input.")
            capture({"stage": "resume_task", "task_id": task_id})
            try:
                return await client.resume_task(task, capture)
            except RemoteTaskFailed as exc:
                capture({"stage": "warning", "reason": "resume_task_failed", "task_id": task_id,
                         "message": str(exc)})
        return None
