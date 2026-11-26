#!/usr/bin/env python3
"""Doubao 2.0 recording transcription with Kaldi/Lhotse input and speaker labels."""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import math
import os
import sys
import uuid
from time import monotonic
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit

import asr_filetrans_common as common

API_KEY = ""
BASE_URL = "https://openspeech.bytedance.com/api/v3/auc/bigmodel"


class TaskQueryError(RuntimeError):
    """The API returned a business failure for a queried task."""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = common.make_parser(__doc__)
    parser.set_defaults(model="bigmodel")
    for action in parser._actions:
        if action.dest == "upload":
            action.help = "Submit local PCM16 WAV as audio.data Base64 (not documented for the standard API)."
    parser.add_argument("--api-key", default="", help="Overrides DOUBAO_API_KEY and API_KEY in this script.")
    parser.add_argument("--app-id", default=os.getenv("DOUBAO_APP_ID", ""), help="Legacy console APP ID.")
    parser.add_argument("--access-key", default=os.getenv("DOUBAO_ACCESS_KEY", ""), help="Legacy console access token.")
    parser.add_argument("--resource-id", default="volc.seedasr.auc", help="2.0 resource ID.")
    parser.add_argument("--language", default="", help="Omit for automatic Chinese/English recognition.")
    parser.add_argument("--audio-format", choices=["wav", "mp3", "ogg", "spx", "amr", "aac", "m4a"],
                        help="Otherwise infer from the URL path suffix (ignores signed query parameters).")
    parser.add_argument("--ssd-version", choices=["200", "300"], default="200")
    parser.add_argument("--ssd-mode", type=int, choices=[0, 1], default=0, help="SSD 200: 0 short audio, 1 long audio.")
    return parser.parse_args(argv)


def parse_segments(payload: dict, duration: float, capture: Callable | None = None) -> list[common.Segment]:
    remote_ms = payload.get("audio_info", {}).get("duration")
    if remote_ms is not None:
        remote = float(remote_ms) / 1000
        if not math.isfinite(remote) or abs(remote - duration) > 0.05:
            raise ValueError(f"Doubao audio duration {remote} differs from cut {duration}; URL must span the exact cut.")
    result = payload.get("result")
    if not isinstance(result, dict):
        raise ValueError("Doubao response has no result object.")
    utterances = result.get("utterances", [])
    if not isinstance(utterances, list):
        raise ValueError("Doubao utterances must be an array.")
    if not utterances and result.get("text", "").strip():
        raise ValueError("Doubao transcript has no utterance timestamps; cannot invent alignment.")
    segments = []
    for utterance in utterances:
        text = utterance.get("text", "")
        if not isinstance(text, str):
            raise ValueError("Doubao utterance text must be a string.")
        if not text.strip():
            continue
        additions = utterance.get("additions") or {}
        speaker = additions.get("speaker", additions.get("speaker_id", utterance.get("speaker_id")))
        segment = common.checked_segment(float(utterance["start_time"]) / 1000,
                                         float(utterance["end_time"]) / 1000,
                                         speaker, text.strip(), duration, capture,
                                         allow_zero_duration=True)
        if segment:
            segments.append(segment)
    return sorted(segments, key=lambda item: (item.start, item.end))


class DoubaoClient(common.BaseClient):
    status_key = "doubao_asr_filetrans"
    max_audio_seconds = 5 * 3600
    max_file_bytes = 512 * 1024**2

    @staticmethod
    def validate_args(args: argparse.Namespace) -> None:
        if not (args.api_key or os.getenv("DOUBAO_API_KEY") or API_KEY).strip() and not (args.app_id and args.access_key):
            raise ValueError("Set DOUBAO_API_KEY/--api-key, or both DOUBAO_APP_ID and DOUBAO_ACCESS_KEY.")
        if not args.url_scp and not args.upload:
            raise ValueError("Specify --url-scp, or --upload to submit local WAV via audio.data (Base64; undocumented for standard API).")
        if not args.url_scp and args.audio_format not in (None, "wav"):
            raise ValueError("Local uploads are encoded as PCM16 WAV; --audio-format must be wav or omitted.")
        if args.diarization and args.language not in ("", "zh-CN"):
            raise ValueError("Speaker separation requires --language zh-CN or omitted --language; otherwise use --no-diarization.")
        if not args.resource_id.strip():
            raise ValueError("--resource-id must not be empty.")
        if args.ssd_version == "300" and args.ssd_mode != 0:
            raise ValueError("--ssd-mode 1 is only supported with --ssd-version 200.")

    def __init__(self, args: argparse.Namespace, session: Any):
        super().__init__(args, session)
        self.key = (args.api_key or os.getenv("DOUBAO_API_KEY") or API_KEY).strip()
        self.pending_tasks: dict[str, dict] = {}
        self.task_history: dict[str, list[dict]] = {}
        self.raw_results: dict[str, list[dict]] = {}

    async def initialize(self) -> None:
        if not self.args.resume:
            return
        output, raw, service_log = common.output_paths(self.args)
        raw = raw or output.parent / "raw.jsonl"
        if raw.exists():
            for row in common.iter_jsonl(raw):
                if "cut_id" not in row:
                    continue
                for payload in row.get("transcripts", []):
                    if isinstance(payload, dict) and isinstance(payload.get("result"), dict):
                        self.raw_results.setdefault(str(row["cut_id"]), []).append(payload)
        if not service_log.exists():
            return
        for event in common.iter_jsonl(service_log):
            if event.get("output_path") != str(output.resolve()) or "cut_id" not in event:
                continue
            identity = str(event["cut_id"])
            stage = event.get("stage")
            if stage == "request" and event.get("task_id") and event.get("resource_id"):
                saved = dict(event)
                self.pending_tasks[identity] = saved
                self.task_history.setdefault(identity, []).append(saved)
            elif identity in self.pending_tasks:
                saved = self.pending_tasks[identity]
                if stage == "submitted" and event.get("task_id"):
                    saved["task_id"] = event["task_id"]
                elif stage == "submit":
                    code = event.get("api_status_code", "")
                    if code and code != "20000000":
                        saved["rejected"] = True
                        self.pending_tasks.pop(identity)
                # Poll/resume events may refer to an older task. Do not overwrite
                # the latest submission's ID with those unrelated events.

    async def api_request(self, stage: str, task_id: str, body: dict, capture: Callable,
                          deadline: float) -> tuple[str, dict]:
        # The service reports business status in HTTP headers, including empty submit bodies.
        await (self.submit_limiter if stage == "submit" else self.poll_limiter).acquire(deadline)
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Doubao task timed out; the server task may still be running.")
        headers = {"X-Api-Resource-Id": self.args.resource_id, "X-Api-Request-Id": task_id}
        if self.key:
            headers["X-Api-Key"] = self.key
        else:
            headers.update({"X-Api-App-Key": self.args.app_id, "X-Api-Access-Key": self.args.access_key})
        if stage == "submit":
            headers["X-Api-Sequence"] = "-1"
        timeout = min(self.args.request_timeout, remaining)
        async with asyncio.timeout(timeout):
            response = await self.session.post(BASE_URL + ("/submit" if stage == "submit" else "/query"),
                                               headers=headers, json=body, timeout=timeout)
        code = response.headers.get("X-Api-Status-Code", "")
        event = {"stage": stage, "task_id": task_id, "status_code": response.status_code,
                 "api_status_code": code, "api_message": response.headers.get("X-Api-Message", ""),
                 "log_id": response.headers.get("X-Tt-Logid", "")}
        # Persist a server-assigned ID before polling or returning to the caller.
        if stage == "submit" and 200 <= response.status_code < 300 and code == "20000000":
            try:
                submitted = response.json() if response.content else {}
            except ValueError:
                submitted = {}
            if isinstance(submitted, dict) and submitted.get("task_id"):
                event["task_id"] = submitted["task_id"]
            event["stage"] = "submitted"
        capture(event)
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"Doubao {stage}: HTTP {response.status_code}, API status {code}.")
        allowed = {"20000000"} if stage == "submit" else {"20000000", "20000001", "20000002", "20000003"}
        if code not in allowed:
            raise (TaskQueryError if stage == "poll" and code else RuntimeError)(f"Doubao {stage}: API status {code!r}: {event['api_message']} (log_id={event['log_id']}).")
        payload = response.json() if response.content else {}
        if not isinstance(payload, dict):
            raise ValueError(f"Doubao {stage}: expected a JSON object.")
        return code, payload

    async def transcribe(self, cut: Any, audio_url: str | None, capture: Callable) -> dict:
        if audio_url is None:
            audio = {"format": "wav", "rate": cut.sampling_rate, "bits": 16, "channel": 1}
            # Check manifest identity without reading/re-uploading audio on resume.
            identity = {"recording": cut.recording.to_dict(), "start": cut.start,
                        "duration": cut.duration, "channel": cut.channel,
                        "mono_mode": self.args.mono_mode}
            local_fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        else:
            common.public_url(audio_url)
            audio_format = self.args.audio_format or urlsplit(audio_url).path.rsplit(".", 1)[-1].lower()
            if audio_format not in {"wav", "mp3", "ogg", "spx", "amr", "aac", "m4a"}:
                raise ValueError("Cannot infer audio format from URL; set --audio-format.")
            audio = {"url": audio_url, "format": audio_format}
            local_fingerprint = None
        if self.args.language:
            audio["language"] = self.args.language
        request = {"model_name": "bigmodel", "show_utterances": True,
                   "enable_speaker_info": self.args.diarization}
        if self.args.diarization:
            request["ssd_version"] = self.args.ssd_version
            if self.args.ssd_version == "200":
                request["ssd_mode"] = self.args.ssd_mode
        body = {"user": {"uid": self.args.app_id or "benchmark"}, "audio": audio, "request": request}
        deadline = monotonic() + self.args.task_timeout
        identity = str(getattr(cut, "id", ""))
        saved = self.pending_tasks.get(identity)

        def matches(candidate: dict) -> bool:
            previous = candidate.get("request", {})
            return (candidate.get("resource_id") == self.args.resource_id
                    and previous.get("request") == request and previous.get("audio") == audio
                    and candidate.get("local_fingerprint") == local_fingerprint
                    and all(name not in candidate or candidate[name] == getattr(cut, name, None)
                            for name in ("start", "duration")))

        if saved and not matches(saved):
            raise ValueError("Saved Doubao task input/settings differ; restore the original arguments or use a new output/log path.")
        # Raw may already contain a completed result even when saving the output
        # failed. Reuse the latest valid result without appending duplicate raw.
        for payload in reversed(self.raw_results.get(identity, [])):
            metadata = payload.get("_doubao_request")
            if metadata is not None and not matches(metadata):
                continue
            try:
                self.parse_segments(payload, cut.duration)
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            capture({"stage": "raw_reuse", "task_id": payload.get("_doubao_task_id")})
            return payload

        candidates = self.task_history.get(identity, []) or ([saved] if saved else [])
        queried = set()
        for candidate in reversed(candidates):
            task_id = candidate["task_id"]
            if candidate.get("rejected") or task_id in queried or not matches(candidate):
                continue
            queried.add(task_id)
            capture({"stage": "resume_task", "task_id": task_id, "resource_id": self.args.resource_id})
            try:
                return await self.poll_result(task_id, capture, deadline, candidate)
            except TaskQueryError as exc:
                capture({"stage": "resume_task_failed", "task_id": task_id, "error": str(exc)})
                common.LOG.warning("%s: saved task %s failed; checking remaining tasks before resubmitting: %s", identity, task_id, exc)
        # All distinct historical candidates were checked. Submit at most once
        # for this audio in this run; a failure of the new task is not recursive.
        if queried:
            capture({"stage": "resubmit", "previous_task_ids": sorted(queried)})
        task_id = str(uuid.uuid4())
        event = {"stage": "request", "task_id": task_id, "resource_id": self.args.resource_id,
                 "request": body, "local_fingerprint": local_fingerprint}
        if audio_url is None:
            async with self.upload_slots:
                with await self.encode(cut) as buffer:
                    encoded = base64.b64encode(buffer.getbuffer()).decode("ascii")
                # Log metadata only; do not retain Base64 in logs or resume state.
                capture(event)
                upload_body = {**body, "audio": {**audio, "data": encoded}}
                try:
                    _, submitted = await self.api_request("submit", task_id, upload_body, capture, deadline)
                finally:
                    del upload_body, encoded
        else:
            capture(event)
            _, submitted = await self.api_request("submit", task_id, body, capture, deadline)
        task_id = submitted.get("task_id") or task_id
        return await self.poll_result(task_id, capture, deadline, event)

    async def poll_result(self, task_id: str, capture: Callable, deadline: float, metadata: dict) -> dict:
        while True:
            code, result = await self.api_request("poll", task_id, {}, capture, deadline)
            if code == "20000003":
                result = {**result, "result": {"text": "", "utterances": []}}
            if code in {"20000000", "20000003"}:
                # Include provenance for future raw reuse without storing audio.data.
                result = {**result, "_doubao_task_id": task_id,
                          "_doubao_request": {key: metadata[key] for key in
                              ("resource_id", "request", "local_fingerprint", "start", "duration") if key in metadata}}
                return self.recognition(result, capture)
            await self.pause(deadline)

    parse_segments = staticmethod(parse_segments)


def run(args: argparse.Namespace) -> int:
    return asyncio.run(common.run_async(args, DoubaoClient))


if __name__ == "__main__":
    sys.exit(common.main_for(parse_args, DoubaoClient))
