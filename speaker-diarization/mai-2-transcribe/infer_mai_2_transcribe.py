#!/usr/bin/env python3
"""Transcribe Kaldi/Lhotse audio with MAI-Transcribe 2 through OpenRouter."""
from __future__ import annotations

import argparse
import asyncio
import base64
import os
import io
import json
import math
import logging
import shutil
import subprocess
import uuid
from urllib.parse import urlsplit
import sys
from time import monotonic
from typing import Any, Callable, Sequence

import asr_filetrans_common as common

API_KEY = ""
MODEL = "microsoft/mai-transcribe-2"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = common.make_parser(__doc__)
    parser.set_defaults(diarization=True, request_timeout=7200, raw="AUTO")
    parser.add_argument("--api-key", default="", help="Overrides OPENROUTER_API_KEY and API_KEY in this script.")
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--diarization", dest="diarization", action="store_true", help="Enable diarization (default).")
    parser.add_argument("--language-code", default="", help="Language hint; empty enables detection.")
    parser.add_argument("--keyterms", nargs="+", help="Vocabulary hints passed to Azure phraseList.phrases.")
    parser.add_argument("--transcribe-style", choices=("clean", "verbatim"), help="Azure transcription style.")
    parser.add_argument("--audio-format", choices=("flac", "mp3", "wav"), default="flac")
    parser.add_argument("--mp3-bitrate", type=int, default=None, choices=(8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320), help="Optional maximum MP3 bitrate in kbps; otherwise choose the highest that fits.")
    parser.add_argument("--mp3-max-mb", type=float, default=24, help="Encoded MP3 size budget in decimal MB; default leaves headroom below 25 MB.")
    parser.add_argument("--oss-upload", action="store_true", help="Upload encoded audio to OSS and submit its signed HTTPS URL.")
    parser.add_argument("--oss-endpoint", default=os.getenv("OSS_ENDPOINT", ""))
    parser.add_argument("--oss-bucket", default=os.getenv("OSS_BUCKET_NAME", ""))
    parser.add_argument("--oss-prefix", default="mai-transcribe-2")
    parser.add_argument("--oss-url-expiry", type=int, default=86400, help="Signed URL lifetime in seconds; uploaded objects are retained.")
    return parser.parse_args(argv)


def parse_segments(payload: dict, duration: float, capture: Callable | None = None,
                   *, segment_gap: float = 1, diarization: bool = True) -> list[common.Segment]:
    if not isinstance(payload.get("text"), str):
        raise ValueError("OpenRouter response has no transcript text string.")
    words = payload.get("words")
    if not isinstance(words, list):
        raise ValueError("OpenRouter response has no words array; verbose_json word timestamps are required.")
    if not words and payload["text"].strip():
        raise ValueError("Transcript has no word timestamps; refusing to invent alignment.")
    segments = []
    for word in words:
        if not isinstance(word, dict) or not isinstance(word.get("word"), str):
            raise ValueError("Each timestamped word must contain a word string.")
        text = word["word"].strip()
        if not text:
            continue
        speaker = word.get("speaker")
        if speaker is None or speaker == "":
            speaker = word.get("speaker_label")
        if diarization and (speaker is None or speaker == ""):
            raise ValueError("Diarization requested but a word has no speaker label; use --no-diarization if intended.")
        start, end = float(word["start"]), float(word["end"])
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError(f"Invalid timestamps: {start}, {end}.")
        # Codec padding/provider alignment may extend beyond the actual cut.
        # Keep trailing words, including those clamped to zero duration, but
        # leave reversed intervals for the common validator to reject.
        if end >= start and end > duration:
            clipped_start, clipped_end = min(start, duration), duration
            if capture:
                capture({"stage": "warning", "reason": "timestamps_clipped_to_cut",
                         "message": f"Clipped word [{start}, {end}] to [{clipped_start}, {clipped_end}].",
                         "start": start, "end": end,
                         "clipped_start": clipped_start, "clipped_end": clipped_end})
            start, end = clipped_start, clipped_end
        segment = common.checked_segment(start, end,
                                         speaker if diarization else None, text, duration, capture,
                                         allow_zero_duration=True)
        if segment:
            segments.append(segment)
    return common.merge_words(segments, segment_gap)


def encode_audio(cut: Any, args: argparse.Namespace) -> io.BytesIO:
    import numpy as np
    import soundfile as sf

    audio = np.asarray(cut.load_audio(), dtype=np.float32)
    if audio.ndim != 2 or not audio.shape[0] or not audio.shape[1]:
        raise ValueError("Expected nonempty [channels, samples] audio.")
    mono = audio.mean(axis=0) if args.mono_mode == "mixdown" else audio[0]
    if not np.isfinite(mono).all():
        raise ValueError("Audio contains NaN/Inf.")
    with io.BytesIO() as buffer:
        if args.audio_format == "mp3":
            # MPEG-2/2.5 and MPEG-1 have different legal CBR rates.
            if cut.sampling_rate >= 32000:
                rates = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320]
            else:
                rates = [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]
                if cut.sampling_rate < 16000:
                    rates = [rate for rate in rates if rate <= 64]
            budget = min(int(args.mp3_max_mb * 1_000_000), int(args.max_upload_mb * 1024**2))
            seconds = mono.size / cut.sampling_rate
            rates = [rate for rate in rates if (args.mp3_bitrate is None or rate <= args.mp3_bitrate)
                     and seconds * rate * 1000 / 8 <= budget]
            if not rates:
                raise ValueError("MP3 cannot fit the size budget even at the minimum bitrate; split the audio or increase --mp3-max-mb/--max-upload-mb.")
            pcm = mono.astype("<f4").tobytes()
            deadline = monotonic() + args.task_timeout
            for rate in reversed(rates):
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("MP3 encoding timed out.")
                result = subprocess.run(
                    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "f32le",
                     "-ar", str(cut.sampling_rate), "-ac", "1", "-i", "pipe:0",
                     "-c:a", "libmp3lame", "-b:a", f"{rate}k", "-f", "mp3", "pipe:1"],
                    input=pcm, capture_output=True, timeout=remaining, check=False)
                if result.returncode:
                    raise RuntimeError("MP3 encoding failed: " + result.stderr.decode(errors="replace")[:1000])
                data = result.stdout
                if not data:
                    raise ValueError("MP3 encoder returned empty audio.")
                if len(data) <= budget:
                    logging.getLogger(__name__).info("MP3 %s: %d kbps, %d bytes (budget %d)",
                                                     getattr(cut, "id", ""), rate, len(data), budget)
                    break
            else:
                raise ValueError("Encoded MP3 exceeds size budget even at the minimum bitrate; split the audio.")

        else:
            sf.write(buffer, mono, cut.sampling_rate, format=args.audio_format.upper(), subtype="PCM_16")
            data = buffer.getvalue()
    if not data or len(data) > int(args.max_upload_mb * 1024**2):
        raise ValueError("Encoded audio is empty or exceeds --max-upload-mb.")
    return io.BytesIO(data)


class OssUploader:
    def __init__(self, args: argparse.Namespace):
        import oss2

        key, secret = os.getenv("OSS_ACCESS_KEY_ID", ""), os.getenv("OSS_ACCESS_KEY_SECRET", "")
        if not all((key, secret, args.oss_endpoint, args.oss_bucket)):
            raise ValueError("OSS requires OSS_ACCESS_KEY_ID, OSS_ACCESS_KEY_SECRET, OSS_ENDPOINT and OSS_BUCKET_NAME.")
        endpoint = args.oss_endpoint
        if "://" not in endpoint:
            endpoint = "https://" + endpoint
        common.public_url(endpoint)
        if urlsplit(endpoint).scheme != "https" or "-internal." in urlsplit(endpoint).netloc:
            raise ValueError("Use a public HTTPS OSS endpoint.")
        token = os.getenv("OSS_SECURITY_TOKEN", "")
        auth = oss2.StsAuth(key, secret, token) if token else oss2.Auth(key, secret)
        self.bucket = oss2.Bucket(auth, endpoint, args.oss_bucket, connect_timeout=args.request_timeout)
        self.prefix = f"{args.oss_prefix.strip('/')}/{uuid.uuid4().hex}".lstrip("/")
        self.expiry = args.oss_url_expiry

    def upload(self, data: bytes, audio_format: str) -> tuple[str, str]:
        key = f"{self.prefix}/{uuid.uuid4().hex}.{audio_format}"
        mime = {"flac": "audio/flac", "wav": "audio/wav", "mp3": "audio/mpeg"}[audio_format]
        result = self.bucket.put_object(key, data, headers={"Content-Type": mime, "x-oss-object-acl": "private"})
        if not 200 <= result.status < 300:
            raise RuntimeError(f"OSS upload failed: HTTP {result.status}.")
        return common.public_url(self.bucket.sign_url("GET", key, self.expiry, slash_safe=True)), key


class MaiClient(common.BaseClient):
    status_key = "openrouter_mai_2_transcribe"
    preserve_output_order = False

    async def encode(self, cut: Any) -> io.BytesIO:
        return await asyncio.to_thread(encode_audio, cut, self.args)

    async def initialize(self) -> None:
        self.uploader = OssUploader(self.args) if self.args.oss_upload else None

    @staticmethod
    def validate_args(args: argparse.Namespace) -> None:
        if not (args.api_key or os.getenv("OPENROUTER_API_KEY") or API_KEY).strip():
            raise ValueError("Set OPENROUTER_API_KEY, --api-key or API_KEY in the script.")
        common.public_url(args.base_url)
        if not math.isfinite(args.mp3_max_mb) or args.mp3_max_mb <= 0:
            raise ValueError("--mp3-max-mb must be positive and finite.")
        if args.oss_upload and (args.url_scp is not None or args.upload):
            raise ValueError("--oss-upload cannot be combined with --url-scp or --upload.")
        if args.oss_upload and args.oss_url_expiry <= args.task_timeout + args.request_timeout:
            raise ValueError("--oss-url-expiry must exceed --task-timeout + --request-timeout.")
        if args.url_scp is None and args.audio_format == "mp3" and not shutil.which("ffmpeg"):
            raise ValueError("MP3 encoding requires ffmpeg with libmp3lame on PATH.")
        if not args.model.strip():
            raise ValueError("--model must not be empty.")
        if args.keyterms and any(not term.strip() for term in args.keyterms):
            raise ValueError("--keyterms must be nonempty strings.")

    def __init__(self, args: argparse.Namespace, session: Any):
        super().__init__(args, session)
        self.base = args.base_url.rstrip("/")
        self.key = (args.api_key or os.getenv("OPENROUTER_API_KEY") or API_KEY).strip()

    async def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.key}"}

    def parameters(self) -> dict:
        azure = {"diarization": {"enabled": self.args.diarization}}
        if self.args.keyterms:
            azure["phraseList"] = {"phrases": self.args.keyterms}
        if self.args.transcribe_style:
            azure["enhancedMode"] = {"modelOptions": {"transcribeStyle": self.args.transcribe_style}}
        parameters = {"model": self.args.model, "response_format": "verbose_json",
                      "timestamp_granularities": ["word"],
                      "provider": {"options": {"azure": azure}}}
        if self.args.language_code:
            parameters["language"] = self.args.language_code
        return parameters

    async def transcribe(self, cut: Any, audio_url: str | None, capture: Callable) -> dict:
        deadline = monotonic() + self.args.task_timeout
        parameters = self.parameters()
        async with asyncio.timeout(self.args.task_timeout):
            if audio_url is not None:
                body = {**parameters, "input_audio": {"url": self.validate_audio_url(audio_url)}}
                capture({"stage": "request", "parameters": parameters, "audio_source": "url"})
            else:
                async with self.upload_slots:
                    buffer = await self.encode(cut)
                    try:
                        data = buffer.getvalue()
                    finally:
                        buffer.close()
                    metadata = {"stage": "request", "parameters": parameters,
                                "file": "audio." + self.args.audio_format, "file_size_bytes": len(data)}
                    if self.args.oss_upload:
                        url, key = await asyncio.to_thread(self.uploader.upload, data, self.args.audio_format)
                        body = {**parameters, "input_audio": {"url": url}}
                        metadata.update(audio_source="oss", object_key=key)
                    else:
                        body = {**parameters, "input_audio": {
                            "data": base64.b64encode(data).decode("ascii"), "format": self.args.audio_format}}
                        metadata.update(audio_source="inline")
                    capture(metadata)
            # Exact JSON size, including base64 and metadata, against observed gateway cap.
            request_data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
            if len(request_data) > 50 * 1024**2:
                raise ValueError("Request exceeds the OpenRouter 50 MiB gateway limit; use --oss-upload, --url-scp or --audio-format mp3.")
            logger = logging.getLogger(__name__)
            logger.info("%s: submitting transcription (%d request bytes)", getattr(cut, "id", ""), len(request_data))
            submitted_at = monotonic()
            payload = await self.request("POST", self.base + "/audio/transcriptions",
                                         stage="submit", capture=capture, deadline=deadline,
                                         auth=True, content=request_data,
                                         headers={"Content-Type": "application/json"})
            logger.info("%s: received transcription after %.1fs", getattr(cut, "id", ""), monotonic() - submitted_at)
            return self.recognition(payload, capture)

    def parse_segments(self, payload: dict, duration: float,
                       capture: Callable | None = None) -> list[common.Segment]:
        return parse_segments(payload, duration, capture, segment_gap=self.args.segment_gap,
                              diarization=self.args.diarization)


def run(args: argparse.Namespace) -> int:
    return asyncio.run(common.run_async(args, MaiClient))


if __name__ == "__main__":
    sys.exit(common.main_for(parse_args, MaiClient))
