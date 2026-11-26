"""Local audio loading, resampling and soulx-audio slice URI support."""

from __future__ import annotations

import math
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qs, urlencode, urlparse


AUDIO_SCHEME = "soulx-audio"
AUDIO_HOST = "slice"
AUDIO_VERSION = 1


@dataclass(frozen=True)
class AudioSpan:
    audio_path: str
    offset: float
    duration: float
    channels: tuple[int, ...]
    role: str = "query"


def _finite_non_negative(value: Any, field: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{field} must be a finite non-negative number: {value!r}")
    return result


def _channels(value: Any) -> tuple[int, ...]:
    if isinstance(value, str):
        items = value.split(",") if value else []
    elif isinstance(value, Sequence):
        items = value
    else:
        items = [value]
    channels = tuple(int(item) for item in items)
    if not channels or any(channel < 0 for channel in channels):
        raise ValueError(f"channels must contain non-negative indexes: {value!r}")
    if len(set(channels)) != len(channels):
        raise ValueError(f"channels must not contain duplicates: {value!r}")
    return channels


def _float_text(value: float) -> str:
    return f"{value:.9f}".rstrip("0").rstrip(".") or "0"


def audio_span_from_mapping(
    span: Mapping[str, Any],
    *,
    audio_root: str | Path | None = None,
) -> AudioSpan:
    path = Path(str(span["audio_path"])).expanduser()
    if not path.is_absolute():
        path = Path(audio_root or Path.cwd()).expanduser() / path
    duration = _finite_non_negative(span["duration"], "duration")
    if duration <= 0.0:
        raise ValueError(f"duration must be positive: {duration!r}")
    return AudioSpan(
        audio_path=str(path.resolve(strict=False)),
        offset=_finite_non_negative(span.get("offset", 0.0), "offset"),
        duration=duration,
        channels=_channels(span.get("channels", [0])),
        role=str(span.get("role", "query") or "query"),
    )


def encode_audio_uri(span: AudioSpan | Mapping[str, Any]) -> str:
    if not isinstance(span, AudioSpan):
        span = audio_span_from_mapping(span)
    query = urlencode(
        {
            "v": str(AUDIO_VERSION),
            "path": span.audio_path,
            "offset": _float_text(span.offset),
            "duration": _float_text(span.duration),
            "channels": ",".join(str(channel) for channel in span.channels),
            "role": span.role,
        }
    )
    return f"{AUDIO_SCHEME}://{AUDIO_HOST}?{query}"


def is_audio_uri(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(f"{AUDIO_SCHEME}://")


def decode_audio_uri(uri: str) -> AudioSpan:
    parsed = urlparse(uri)
    if parsed.scheme != AUDIO_SCHEME or parsed.netloc != AUDIO_HOST:
        raise ValueError(f"Unsupported virtual audio URI: {uri!r}")
    values = parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True)

    def one(key: str, default: str | None = None) -> str:
        items = values.get(key)
        if items is None:
            if default is not None:
                return default
            raise ValueError(f"Virtual audio URI is missing {key!r}: {uri!r}")
        if len(items) != 1:
            raise ValueError(f"Virtual audio URI repeats {key!r}: {uri!r}")
        return items[0]

    version = int(one("v"))
    if version != AUDIO_VERSION:
        raise ValueError(f"Unsupported virtual audio URI version: {version}")
    duration = _finite_non_negative(one("duration"), "duration")
    if duration <= 0.0:
        raise ValueError(f"duration must be positive: {duration!r}")
    return AudioSpan(
        audio_path=one("path"),
        offset=_finite_non_negative(one("offset"), "offset"),
        duration=duration,
        channels=_channels(one("channels")),
        role=one("role", "query"),
    )


def resample_audio(waveform: Any, *, source_rate: int, target_rate: int) -> Any:
    if min(source_rate, target_rate) <= 0:
        raise ValueError("Audio sampling rates must be positive")
    if source_rate == target_rate:
        return waveform
    import numpy as np

    try:
        import soxr

        return np.asarray(
            soxr.resample(waveform, source_rate, target_rate), dtype=np.float32
        )
    except ImportError:
        try:
            from scipy.signal import resample_poly
        except ImportError as exc:
            raise ImportError(
                "Resampling virtual audio requires soxr or scipy."
            ) from exc
        divisor = gcd(source_rate, target_rate)
        return resample_poly(
            waveform, target_rate // divisor, source_rate // divisor
        ).astype(np.float32, copy=False)


def load_audio_span(
    uri_or_span: str | AudioSpan,
    *,
    sampling_rate: int = 16000,
) -> tuple[Any, int]:
    """Load and mix a virtual span to mono, padding a short file tail with zero."""
    import numpy as np
    import soundfile as sf

    if sampling_rate <= 0:
        raise ValueError(f"sampling_rate must be positive: {sampling_rate}")
    span = decode_audio_uri(uri_or_span) if isinstance(uri_or_span, str) else uri_or_span
    path = Path(span.audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {path}")

    with sf.SoundFile(str(path), mode="r") as stream:
        source_rate = int(stream.samplerate)
        start_frame = int(round(span.offset * source_rate))
        requested_frames = max(1, int(round(span.duration * source_rate)))
        if start_frame >= len(stream):
            raise ValueError(
                f"Audio span begins after EOF: path={path} offset={span.offset}"
            )
        invalid = [channel for channel in span.channels if channel >= stream.channels]
        if invalid:
            raise ValueError(
                f"Requested channels {invalid} are unavailable in {path}; "
                f"file has {stream.channels} channel(s)."
            )
        stream.seek(start_frame)
        samples = stream.read(
            frames=requested_frames, dtype="float32", always_2d=True
        )

    if samples.shape[0] < requested_frames:
        samples = np.pad(samples, ((0, requested_frames - samples.shape[0]), (0, 0)))
    waveform = samples[:, list(span.channels)].mean(axis=1, dtype=np.float32)
    if source_rate != sampling_rate:
        waveform = resample_audio(waveform, source_rate=source_rate, target_rate=sampling_rate)
    return np.ascontiguousarray(waveform, dtype=np.float32), sampling_rate


def load_audio_source(audio: Any, *, sampling_rate: int = 16000) -> Any:
    """Load either a virtual span or a normal local path as mono float32."""
    if is_audio_uri(audio):
        return load_audio_span(audio, sampling_rate=sampling_rate)[0]
    if not isinstance(audio, (str, Path)):
        return audio
    span = AudioSpan(str(Path(audio).expanduser()), 0.0, 0.0, (0,))
    import numpy as np
    import soundfile as sf

    samples, source_rate = sf.read(
        span.audio_path, dtype="float32", always_2d=True
    )
    waveform = samples.mean(axis=1, dtype=np.float32)
    if int(source_rate) != sampling_rate:
        waveform = resample_audio(waveform, source_rate=int(source_rate), target_rate=sampling_rate)
    return np.ascontiguousarray(waveform, dtype=np.float32)
