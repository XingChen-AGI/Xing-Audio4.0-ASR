"""Offline adaptation of Microsoft's ASR repetition-loop recovery.

Reference: microsoft/VibeVoice/vllm_plugin/tests/test_api_auto_recover.py.
Scan the entire completed response, since a JSON closing bracket can hide a
loop from the streaming example's tail-only check. Retry the same audio rather
than appending an assistant prefix to a batched offline request.
"""

from __future__ import annotations

import hashlib
import math
import re


# The official example uses 10 repeats, a 10-character minimum pattern, and a
# 400-character window. Fixed-size backreferences also catch loops inside JSON.
_CHAR_PATTERNS = [
    (size, re.compile(rf"(.{{{size}}})(?:\1){{9}}", re.DOTALL))
    for size in range(10, 41)
]
_WORD_PATTERNS = [
    (size, re.compile(rf"(?<!\S)((?:\S+ ){{{size - 1}}}\S+)(?: \1){{9}}(?= |$)"))
    for size in range(2, 6)
]

GENERATION_SETTINGS = (
    "repetition_penalty", "presence_penalty", "frequency_penalty", "min_p",
    "repetition_check", "max_retries", "retry_temperature",
    "retry_temperature_step", "retry_top_p", "retry_top_k",
)


def find_repetition(text: str) -> str | None:
    for size, pattern in _CHAR_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            return f"{size}-character pattern repeated at least 10 times at character {match.start()}"
    words = " ".join(text.split())
    for size, pattern in _WORD_PATTERNS:
        if pattern.search(words) is not None:
            return f"{size}-word phrase repeated at least 10 times"
    return None


def sampling_values(args, seed: int, retry: int = 0) -> dict:
    temperature = args.temperature if args.decoding == "sample" else 0.0
    values = dict(
        temperature=temperature,
        top_p=args.top_p if args.decoding == "sample" and args.top_p is not None else 1.0,
        top_k=args.top_k if args.decoding == "sample" and args.top_k is not None else -1,
        min_p=args.min_p if args.decoding == "sample" else 0.0,
        repetition_penalty=args.repetition_penalty,
        presence_penalty=args.presence_penalty,
        frequency_penalty=args.frequency_penalty,
        seed=seed,
    )
    if retry:
        # Match the official 0.2/0.3/0.4 schedule for greedy first attempts.
        # An initially higher sampling temperature is never lowered on retry.
        values.update(
            temperature=min(2.0, max(temperature, args.retry_temperature) + args.retry_temperature_step * (retry - 1)),
            top_p=args.retry_top_p,
            top_k=args.retry_top_k[min(retry - 1, len(args.retry_top_k) - 1)],
            min_p=args.min_p,
            seed=int.from_bytes(hashlib.sha256(f"{seed}\0vibevoice-retry\0{retry}".encode()).digest()[:4], "big"),
        )
    return values


def validate_generation_args(args):
    if not math.isfinite(args.repetition_penalty) or args.repetition_penalty <= 0:
        raise ValueError("--repetition-penalty must be positive and finite")
    for name in ("presence_penalty", "frequency_penalty"):
        value = getattr(args, name)
        if not math.isfinite(value) or not -2 <= value <= 2:
            raise ValueError(f"--{name.replace('_', '-')} must be in [-2, 2]")
    if not math.isfinite(args.min_p) or not 0 <= args.min_p <= 1:
        raise ValueError("--min-p must be in [0, 1]")
    if not isinstance(args.max_retries, int) or args.max_retries < 0:
        raise ValueError("--max-retries must be a non-negative integer")
    if not math.isfinite(args.retry_temperature) or not 0 < args.retry_temperature <= 2:
        raise ValueError("--retry-temperature must be in (0, 2]")
    if not math.isfinite(args.retry_temperature_step) or args.retry_temperature_step < 0:
        raise ValueError("--retry-temperature-step must be non-negative and finite")
    if not math.isfinite(args.retry_top_p) or not 0 < args.retry_top_p <= 1:
        raise ValueError("--retry-top-p must be in (0, 1]")
    if not args.retry_top_k or any(not isinstance(value, int) or value < -1 for value in args.retry_top_k):
        raise ValueError("--retry-top-k requires integers >= -1 (0 or -1 disables top-k)")
