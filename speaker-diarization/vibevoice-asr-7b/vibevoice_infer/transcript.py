"""Convert VibeVoice's JSON responses to the timestamped speaker segments."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

from .data_types import HypothesisSegment, Runtime


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    speaker: str
    text: str


def _json_response(text: str):
    """Read a JSON response, allowing a code fence or trailing model chatter."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"[\[{]", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            if match[0] == "[":
                # A token-limited answer may end halfway through its final
                # segment. Retain every complete preceding JSON object.
                items = []
                position = match.end()
                while position < len(text):
                    while position < len(text) and text[position] in " \t\r\n,":
                        position += 1
                    if position >= len(text) or text[position] != "{":
                        break
                    try:
                        item, position = decoder.raw_decode(text, position)
                    except ValueError:
                        break
                    items.append(item)
                if items:
                    return items
            continue
        if isinstance(value, (list, dict)):
            return value
    return None


def _field(item: dict, *keys: str, default=None):
    for key in keys:
        if key in item:
            return item[key]
    return default


def _speaker(value) -> str:
    if value is None or str(value).strip() == "":
        return "S00"
    text = str(value).strip()
    match = re.fullmatch(r"(?:speaker[ _-]*|s)?(\d+)(?:\.0+)?", text, re.IGNORECASE)
    return f"S{int(match[1]):02d}" if match else text


def parse_transcript(text: str, *, first_line_only: bool = False) -> list[Segment]:
    if first_line_only:
        text = text.split("\n", 1)[0]
    value = _json_response(text.strip())
    if isinstance(value, dict):
        value = value.get("segments", value.get("transcription", [value]))
    if not isinstance(value, list):
        return []
    segments = []
    for item in value:
        if not isinstance(item, dict):
            continue
        try:
            start = float(_field(item, "Start time", "Start", "start_time", "start"))
            end = float(_field(item, "End time", "End", "end_time", "end"))
        except (TypeError, ValueError, OverflowError):
            continue
        content = _field(item, "Content", "text", "content", default="")
        if not math.isfinite(start) or not math.isfinite(end) or not isinstance(content, str):
            continue
        if end <= start or not content.strip():
            continue
        segments.append(Segment(
            start=start, end=end,
            speaker=_speaker(_field(item, "Speaker ID", "Speaker", "speaker_id", "speaker")),
            text=content,
        ))
    return segments


def _normalise_hypothesis_segments(
    parsed_segments: Iterable[Any],
    *,
    duration: float,
    raw_text: str,
    text_fallback: bool,
) -> list[HypothesisSegment]:
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Audio duration must be positive and finite, got {duration!r}.")
    prepared: list[HypothesisSegment] = []
    for parsed in parsed_segments:
        start = min(duration, max(0.0, float(parsed.start)))
        end = min(duration, max(0.0, float(parsed.end)))
        text = " ".join(str(parsed.text or "").split())
        speaker = str(parsed.speaker or "S00").strip() or "S00"
        if text and end > start:
            prepared.append(HypothesisSegment(start=start, end=end, speaker=speaker, text=text))
    if prepared or not text_fallback:
        return prepared
    fallback_text = " ".join(str(raw_text or "").split())
    if not fallback_text:
        return []
    return [HypothesisSegment(start=0.0, end=duration, speaker="S00", text=fallback_text)]


def _parse_model_transcript(
    runtime: Runtime,
    raw_text: str,
    args: Any,
) -> list[Any]:
    parser_kwargs = {}
    if getattr(args, "parse_first_line_only", False):
        parser_kwargs["first_line_only"] = True
    return runtime.parse_transcript(raw_text, **parser_kwargs)
