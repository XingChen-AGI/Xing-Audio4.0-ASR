#!/usr/bin/env python3
"""Evaluate Lhotse cuts with DER and language-aware WER/CER metrics.

--normalization selects MLC-SLM (default), CHiME-8 or AMI/Kaldi-style rules.
Reference language selects normalization for both sides (metadata, then cut ID,
then script), unless --lang explicitly overrides it for all cuts.
Japanese/Korean/Thai use official MLC-SLM character tokens;
Chinese retains legacy normalization. Other languages use official word tokens.
Existing metric filenames are retained, including for character-scored cuts.
"""

from __future__ import annotations

# Allow direct file execution as well as `python -m common.<module>`.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import dataclasses
import inspect
import html
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from lhotse import CutSet
from meeteval.der import md_eval as meeteval_md_eval
from meeteval.io import SegLST
from meeteval.io.rttm import RTTM, RTTMLine
from meeteval.io.uem import UEM, UEMLine
from meeteval.wer import wer

from common.meeteval_text import (
    ENGLISH_NORMALIZATIONS, LANGUAGE_CHOICES, NORMALIZATION_CHOICES,
    cut_language, normalize_mixed_text,
    prepare_meeteval_text, validate_normalization,
)


def _available_cpu_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


DER_METRICS = ("mdeval", "dscore")
DEFAULT_METRICS = (*DER_METRICS, "wer", "cpwer", "greedy_orcwer", "tcpwer")
SUPPORTED_METRICS = (*DEFAULT_METRICS, "orcwer")
DEFAULT_METRIC_WORKERS = min(4, _available_cpu_count())
DEFAULT_ORCWER_WORKERS = min(4, _available_cpu_count())
MEETEVAL_DER_SESSION_ID = "meeteval_der_session"
OVERLONG_HYP_SECONDS_PER_TOKEN = 0.2
OVERLONG_HYP_DURATION_RATIO = 10.0
HALLUCINATION_SECONDS_PER_TOKEN = 0.2
HALLUCINATION_MIN_TOKENS = 40
HALLUCINATION_DURATION_RATIO = 6.0
HALLUCINATION_MIN_EXCESS_SECONDS = 12.0
HALLUCINATION_REPEAT_MIN_TOKENS = 24
HALLUCINATION_REPEAT_RUN = 12
HALLUCINATION_UNIQUE_RATIO = 0.12
HALLUCINATION_TOP_TOKEN_RATIO = 0.65
HALLUCINATION_NGRAM_SIZE = 4
HALLUCINATION_NGRAM_COUNT = 8
HALLUCINATION_NGRAM_COVERAGE = 0.60
HALLUCINATION_MAX_END_EXCESS_SECONDS = 5.0
HALLUCINATION_IDENTICAL_SPAN_MIN_SPEAKERS = 5
HALLUCINATION_REPEATED_SPAN_MIN_SEGMENTS = 5
HALLUCINATION_REPEATED_SPAN_TOLERANCE_SECONDS = 0.05
HALLUCINATION_MAX_SPEAKERS_PER_CUT = 30
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Segment:
    supervision_id: str
    speaker: str
    start: float
    end: float
    words: str
    index: int


@dataclass
class MetricTotals:
    errors: int = 0
    length: int = 0
    insertions: int = 0
    deletions: int = 0
    substitutions: int = 0

    def add(self, result: Any) -> None:
        self.errors += int(result.errors)
        self.length += int(result.length)
        self.insertions += int(result.insertions)
        self.deletions += int(result.deletions)
        self.substitutions += int(result.substitutions)

    @property
    def error_rate(self) -> float | None:
        return self.errors / self.length if self.length else None


@dataclass
class DerResult:
    error_rate: float | None
    errors: float
    length: float
    false_alarm: float
    missed_speech: float
    speaker_confusion: float

    @property
    def insertions(self) -> float:
        return self.false_alarm

    @property
    def deletions(self) -> float:
        return self.missed_speech

    @property
    def substitutions(self) -> float:
        return self.speaker_confusion


@dataclass
class DerTotals:
    errors: float = 0.0
    length: float = 0.0
    false_alarm: float = 0.0
    missed_speech: float = 0.0
    speaker_confusion: float = 0.0

    def add(self, result: DerResult) -> None:
        self.errors += result.errors
        self.length += result.length
        self.false_alarm += result.false_alarm
        self.missed_speech += result.missed_speech
        self.speaker_confusion += result.speaker_confusion

    @property
    def error_rate(self) -> float | None:
        return self.errors / self.length if self.length else None


@dataclass(frozen=True)
class CutEvaluationTask:
    cut_id: str
    reference_segments: tuple[Segment, ...]
    hypothesis_segments: tuple[Segment, ...]
    der_reference_segments: tuple[Segment, ...]
    der_hypothesis_segments: tuple[Segment, ...]
    metrics: tuple[str, ...]
    der_collar: float
    tcpwer_collar: float
    force_all_miss_der: bool


@dataclass
class CutEvaluationResult:
    cut_id: str
    records: dict[str, dict[str, Any]]
    totals: dict[str, MetricTotals | DerTotals]


def _finite_float(
    value: Any,
    *,
    field: str,
    cut_id: str,
    supervision_id: str | None = None,
) -> float:
    location = f"cut {cut_id!r}"
    if supervision_id is not None:
        location += f", supervision {supervision_id!r}"
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{location}: {field} must be numeric, got {value!r}.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{location}: {field} must be finite, got {value!r}.")
    return number


def cut_to_segments(
    cut: Any,
    *,
    keep_empty_text: bool = False,
    skip_indices: set[int] | None = None,
    language: str | None = None,
    normalization: str = "mlc-slm",
) -> list[Segment]:
    """Convert every supervision in a cut to a normalized evaluation segment."""
    cut_id = str(cut.id)
    segments: list[Segment] = []
    skip_indices = skip_indices or set()
    language = cut_language(cut) if language is None else language

    for index, supervision in enumerate(list(cut.supervisions or [])):
        if index in skip_indices:
            continue
        supervision_id = str(getattr(supervision, "id", "") or f"{cut_id}:{index}")
        speaker = str(getattr(supervision, "speaker", "") or "").strip()
        if not speaker:
            raise ValueError(
                f"cut {cut_id!r}, supervision {supervision_id!r}: "
                "speaker must be non-empty."
            )

        start = _finite_float(
            getattr(supervision, "start", None),
            field="start",
            cut_id=cut_id,
            supervision_id=supervision_id,
        )
        duration = _finite_float(
            getattr(supervision, "duration", None),
            field="duration",
            cut_id=cut_id,
            supervision_id=supervision_id,
        )
        if duration < 0:
            raise ValueError(
                f"cut {cut_id!r}, supervision {supervision_id!r}: "
                f"duration must be non-negative, got {duration!r}."
            )
        end = start + duration
        if not math.isfinite(end):
            raise ValueError(
                f"cut {cut_id!r}, supervision {supervision_id!r}: "
                f"end must be finite, got {end!r}."
            )

        original_text = str(getattr(supervision, "text", "") or "")
        words = prepare_meeteval_text(original_text, language, normalization=normalization)
        if not words:
            if not keep_empty_text:
                continue
            words = original_text.strip() or "<eps>"

        segments.append(
            Segment(
                supervision_id=supervision_id,
                speaker=speaker,
                start=start,
                end=end,
                words=words,
                index=index,
            )
        )

    return sorted(segments, key=lambda item: (item.start, item.end, item.index))


def overlong_hypothesis_stats(
    cut: Any, *, language: str | None = None,
    normalization: str = "mlc-slm",
) -> tuple[bool, int, float, float]:
    """Detect hypotheses whose token-count duration estimate is at least 10x too long."""
    cut_id = str(cut.id)
    cut_duration = _finite_float(
        getattr(cut, "duration", None),
        field="cut duration",
        cut_id=cut_id,
    )
    if cut_duration < 0:
        raise ValueError(
            f"cut {cut_id!r}: cut duration must be non-negative, "
            f"got {cut_duration!r}."
        )

    language = cut_language(cut) if language is None else language
    token_count = 0
    for supervision in list(cut.supervisions or []):
        text = prepare_meeteval_text(
            str(getattr(supervision, "text", "") or ""), language,
            normalization=normalization,
        )
        token_count += len(text.split())

    estimated_duration = token_count * OVERLONG_HYP_SECONDS_PER_TOKEN
    threshold_duration = cut_duration * OVERLONG_HYP_DURATION_RATIO
    is_overlong = token_count > 0 and estimated_duration >= threshold_duration
    return is_overlong, token_count, estimated_duration, cut_duration


def _max_repeated_token_run(tokens: list[str]) -> int:
    longest = 0
    current = 0
    previous: str | None = None
    for token in tokens:
        if token == previous:
            current += 1
        else:
            previous = token
            current = 1
        longest = max(longest, current)
    return longest


def _ngram_repeat_stats(tokens: list[str], ngram_size: int) -> tuple[int, float]:
    if len(tokens) < ngram_size:
        return 0, 0.0
    counts: dict[tuple[str, ...], int] = {}
    for index in range(len(tokens) - ngram_size + 1):
        ngram = tuple(tokens[index : index + ngram_size])
        counts[ngram] = counts.get(ngram, 0) + 1
    max_count = max(counts.values(), default=0)
    coverage = (max_count * ngram_size) / len(tokens) if tokens else 0.0
    return max_count, coverage


def _hallucination_reasons(
    cut: Any,
    supervision: Any,
    index: int,
    language: str | None = None,
    normalization: str = "mlc-slm",
) -> tuple[list[str], dict[str, Any]]:
    cut_id = str(cut.id)
    supervision_id = str(getattr(supervision, "id", "") or f"{cut_id}:{index}")
    cut_duration = _finite_float(
        getattr(cut, "duration", None),
        field="cut duration",
        cut_id=cut_id,
    )
    start = _finite_float(
        getattr(supervision, "start", None),
        field="start",
        cut_id=cut_id,
        supervision_id=supervision_id,
    )
    duration = _finite_float(
        getattr(supervision, "duration", None),
        field="duration",
        cut_id=cut_id,
        supervision_id=supervision_id,
    )
    end = start + duration
    text = str(getattr(supervision, "text", "") or "")
    language = cut_language(cut) if language is None else language
    normalized_text = prepare_meeteval_text(text, language, normalization=normalization)
    tokens = normalized_text.split()
    token_count = len(tokens)
    estimated_duration = token_count * HALLUCINATION_SECONDS_PER_TOKEN
    unique_ratio = len(set(tokens)) / token_count if token_count else 1.0
    top_token_ratio = 0.0
    if token_count:
        top_token_ratio = max(tokens.count(token) for token in set(tokens)) / token_count
    max_run = _max_repeated_token_run(tokens)
    ngram_count, ngram_coverage = _ngram_repeat_stats(
        tokens,
        HALLUCINATION_NGRAM_SIZE,
    )

    reasons: list[str] = []
    if token_count >= HALLUCINATION_MIN_TOKENS and estimated_duration >= max(
        cut_duration * HALLUCINATION_DURATION_RATIO,
        cut_duration + HALLUCINATION_MIN_EXCESS_SECONDS,
    ):
        reasons.append("token_duration_too_long")
    if (
        token_count >= HALLUCINATION_REPEAT_MIN_TOKENS
        and max_run >= HALLUCINATION_REPEAT_RUN
    ):
        reasons.append("single_token_repeat_run")
    if (
        token_count >= HALLUCINATION_MIN_TOKENS
        and unique_ratio <= HALLUCINATION_UNIQUE_RATIO
        and top_token_ratio >= HALLUCINATION_TOP_TOKEN_RATIO
    ):
        reasons.append("low_diversity_repetition")
    if (
        token_count >= HALLUCINATION_MIN_TOKENS
        and ngram_count >= HALLUCINATION_NGRAM_COUNT
        and ngram_coverage >= HALLUCINATION_NGRAM_COVERAGE
    ):
        reasons.append("repeated_ngram_loop")
    if (
        token_count >= HALLUCINATION_REPEAT_MIN_TOKENS
        and end > cut_duration + max(
            HALLUCINATION_MAX_END_EXCESS_SECONDS,
            cut_duration * 0.5,
        )
    ):
        reasons.append("timestamp_far_past_cut_duration")

    details = {
        "cut_id": cut_id,
        "supervision_index": index,
        "supervision_id": supervision_id,
        "speaker": str(getattr(supervision, "speaker", "") or ""),
        "start": start,
        "end": end,
        "duration": duration,
        "cut_duration": cut_duration,
        "token_count": token_count,
        "estimated_duration": estimated_duration,
        "unique_ratio": unique_ratio,
        "top_token_ratio": top_token_ratio,
        "max_repeated_token_run": max_run,
        "max_repeated_ngram_count": ngram_count,
        "max_repeated_ngram_coverage": ngram_coverage,
        "text_preview": text[:200],
    }
    return reasons, details


def _identical_span_speaker_hallucination_details(cut: Any) -> dict[int, dict[str, Any]]:
    """Find exact time spans assigned to an impossible number of speakers."""
    cut_id = str(cut.id)
    by_span: dict[tuple[float, float], list[tuple[int, Any]]] = {}
    for index, supervision in enumerate(list(cut.supervisions or [])):
        supervision_id = str(getattr(supervision, "id", "") or f"{cut_id}:{index}")
        start = _finite_float(
            getattr(supervision, "start", None),
            field="start",
            cut_id=cut_id,
            supervision_id=supervision_id,
        )
        duration = _finite_float(
            getattr(supervision, "duration", None),
            field="duration",
            cut_id=cut_id,
            supervision_id=supervision_id,
        )
        end = start + duration
        if not math.isfinite(end):
            raise ValueError(
                f"cut {cut_id!r}, supervision {supervision_id!r}: "
                f"end must be finite, got {end!r}."
            )
        by_span.setdefault((start, end), []).append((index, supervision))

    details_by_index: dict[int, dict[str, Any]] = {}
    for (start, end), entries in by_span.items():
        speakers = sorted(
            {
                str(getattr(supervision, "speaker", "") or "").strip()
                for _, supervision in entries
                if str(getattr(supervision, "speaker", "") or "").strip()
            }
        )
        if len(speakers) < HALLUCINATION_IDENTICAL_SPAN_MIN_SPEAKERS:
            continue
        for index, _ in entries:
            details_by_index[index] = {
                "identical_span_start": start,
                "identical_span_end": end,
                "identical_span_speaker_count": len(speakers),
                "identical_span_speakers": speakers,
            }
    return details_by_index


def _repeated_span_hallucination_details(cut: Any) -> dict[int, dict[str, Any]]:
    """Find time spans repeated too often, allowing small timestamp jitter."""
    cut_id = str(cut.id)
    spans: list[tuple[int, float, float]] = []
    for index, supervision in enumerate(list(cut.supervisions or [])):
        supervision_id = str(getattr(supervision, "id", "") or f"{cut_id}:{index}")
        start = _finite_float(
            getattr(supervision, "start", None),
            field="start",
            cut_id=cut_id,
            supervision_id=supervision_id,
        )
        duration = _finite_float(
            getattr(supervision, "duration", None),
            field="duration",
            cut_id=cut_id,
            supervision_id=supervision_id,
        )
        end = start + duration
        if not math.isfinite(end):
            raise ValueError(
                f"cut {cut_id!r}, supervision {supervision_id!r}: "
                f"end must be finite, got {end!r}."
            )
        spans.append((index, start, end))

    tolerance = HALLUCINATION_REPEATED_SPAN_TOLERANCE_SECONDS
    details_by_index: dict[int, dict[str, Any]] = {}
    for _, anchor_start, anchor_end in spans:
        matches = [
            (index, start, end)
            for index, start, end in spans
            if abs(start - anchor_start) <= tolerance
            and abs(end - anchor_end) <= tolerance
        ]
        if len(matches) < HALLUCINATION_REPEATED_SPAN_MIN_SEGMENTS:
            continue

        match_details = {
            "repeated_span_count": len(matches),
            "repeated_span_start_min": min(start for _, start, _ in matches),
            "repeated_span_start_max": max(start for _, start, _ in matches),
            "repeated_span_end_min": min(end for _, _, end in matches),
            "repeated_span_end_max": max(end for _, _, end in matches),
            "repeated_span_tolerance_seconds": tolerance,
        }
        for index, _, _ in matches:
            previous = details_by_index.get(index)
            if previous is None or len(matches) > previous["repeated_span_count"]:
                details_by_index[index] = match_details
    return details_by_index


def _cut_speaker_hallucination_details(cut: Any) -> dict[str, Any] | None:
    """Return cut-level hallucination details when its speaker count exceeds 30."""
    speakers = sorted(
        {
            str(getattr(supervision, "speaker", "") or "").strip()
            for supervision in list(cut.supervisions or [])
            if str(getattr(supervision, "speaker", "") or "").strip()
        }
    )
    if len(speakers) <= HALLUCINATION_MAX_SPEAKERS_PER_CUT:
        return None
    return {
        "cut_speaker_count": len(speakers),
        "cut_speakers": speakers,
    }


def detect_hallucinated_hypotheses(
    hypothesis_cuts: dict[str, Any],
    *,
    languages: dict[str, str] | None = None,
    normalization: str = "mlc-slm",
) -> tuple[dict[str, set[int]], list[dict[str, Any]]]:
    """Return hypothesis supervisions excluded by text or timestamp rules."""
    skip_indices: dict[str, set[int]] = {}
    records: list[dict[str, Any]] = []
    for cut_id, cut in hypothesis_cuts.items():
        identical_span_details = _identical_span_speaker_hallucination_details(cut)
        repeated_span_details = _repeated_span_hallucination_details(cut)
        cut_speaker_details = _cut_speaker_hallucination_details(cut)
        for index, supervision in enumerate(list(cut.supervisions or [])):
            reasons, details = _hallucination_reasons(
                cut, supervision, index,
                language=languages.get(cut_id) if languages is not None else None,
                normalization=normalization,
            )
            if span_details := identical_span_details.get(index):
                reasons.append("identical_span_too_many_speakers")
                details.update(span_details)
            if span_details := repeated_span_details.get(index):
                reasons.append("repeated_near_identical_span")
                details.update(span_details)
            if cut_speaker_details:
                reasons.append("cut_too_many_speakers")
                details.update(cut_speaker_details)
            if not reasons:
                continue
            skip_indices.setdefault(cut_id, set()).add(index)
            records.append({"reasons": reasons, **details})
    return skip_indices, records


def _siso_transcript(segments: Iterable[Segment]) -> str:
    return " ".join(segment.words for segment in segments)


def build_wer_report_record(task: CutEvaluationTask) -> dict[str, Any]:
    """Align the exact normalized SISO transcripts used for WER (also CER)."""
    import kaldialign

    reference = _siso_transcript(task.reference_segments).split()
    hypothesis = _siso_transcript(task.hypothesis_segments).split()
    # A string sentinel keeps kaldialign's symbol sorting valid. Avoid collisions
    # even when a transcript contains the sentinel literally.
    epsilon = "<eps>"
    vocabulary = set(reference) | set(hypothesis)
    while epsilon in vocabulary:
        epsilon += "_"
    counts = dict(substitutions=0, deletions=0, insertions=0)
    alignment = []
    reference_index = hypothesis_index = 0
    for ref, hyp in kaldialign.align(reference, hypothesis, epsilon):
        operation = (
            "insertion" if ref == epsilon else
            "deletion" if hyp == epsilon else
            "equal" if ref == hyp else "substitution"
        )
        if operation != "equal":
            counts[operation + "s"] += 1
        alignment.append(dict(
            operation=operation,
            reference=None if ref == epsilon else ref,
            hypothesis=None if hyp == epsilon else hyp,
            reference_index=None if ref == epsilon else reference_index,
            hypothesis_index=None if hyp == epsilon else hypothesis_index,
        ))
        reference_index += ref != epsilon
        hypothesis_index += hyp != epsilon
    errors = sum(counts.values())
    return dict(
        cut_id=task.cut_id, reference=reference, hypothesis=hypothesis,
        length=len(reference), errors=errors,
        error_rate=errors / len(reference) if reference else None,
        **counts, alignment=alignment,
    )


def _wer_report_markup(record: dict[str, Any], *, compact: bool) -> str:
    """Group adjacent operations for readable character and word transcripts."""
    from itertools import groupby

    separator = "" if compact else " "
    parts = []
    for operation, items in groupby(record["alignment"], key=lambda x: x["operation"]):
        items = list(items)
        ref = html.escape(separator.join(x["reference"] for x in items if x["reference"] is not None))
        hyp = html.escape(separator.join(x["hypothesis"] for x in items if x["hypothesis"] is not None))
        if operation == "substitution":
            parts.append(f'<u class="substitution">{ref} → {hyp}</u>')
        elif operation == "deletion":
            parts.append(f'<del>{ref}</del>')
        elif operation == "insertion":
            parts.append(f'<span class="insertion">[{hyp}]</span>')
        else:
            parts.append(ref)
    return separator.join(parts)


def write_wer_report(
    tasks: Iterable[CutEvaluationTask], output_dir: Path,
    languages: dict[str, str], *, normalization: str = "mlc-slm",
) -> None:
    """Stream a standalone HTML report and machine-readable token alignment."""
    with (output_dir / "wer_report.html").open("w", encoding="utf-8") as page, (
        output_dir / "wer_report.jsonl"
    ).open("w", encoding="utf-8") as data:
        page.write('<!doctype html><html lang="zh"><meta charset="utf-8">\n<title>WER 错误报表</title><style>\nbody{font-family:system-ui,sans-serif;max-width:1100px;margin:32px auto;padding:0 20px}\nsection{border-top:1px solid #ddd;padding:16px 0;overflow-wrap:anywhere}\nu{color:#9b5600;text-underline-offset:4px}del{color:#b42318}\n.insertion{color:#087443}.transcript{line-height:2;white-space:pre-wrap}\n</style><body><h1>WER 错误报表</h1>\n<p>基于评估归一化和过滤后的文本，按时间顺序拼接，不区分说话人。\n替换：<u>参考词 → 识别词</u>；删除：<del>参考词</del>；插入：[识别词]。\n中文、日文、韩文、泰文按字符计分。明细索引从 0 开始。</p>\n')
        for task in tasks:
            record = build_wer_report_record(task)
            language = languages[task.cut_id]
            record.update(language=language, normalization=normalization)
            data.write(json.dumps(record, ensure_ascii=False) + "\n")
            compact = language in {"Chinese", "Japanese", "Korean", "Thai"}
            separator = "" if compact else " "
            score = "n/a" if record["error_rate"] is None else f'{record["error_rate"]:.2%}'
            page.write(f'<section><h2>{html.escape(task.cut_id)}</h2>')
            page.write(f'<p>WER/CER: {score} · N={record["length"]} · '
                       f'S={record["substitutions"]} · D={record["deletions"]} · '
                       f'I={record["insertions"]}</p>')
            for label, key in (("参考", "reference"), ("识别", "hypothesis")):
                page.write(f'<p class="transcript">{label}：'
                           f'{html.escape(separator.join(record[key]))}</p>')
            page.write('<p class="transcript">对齐：' +
                       _wer_report_markup(record, compact=compact) + '</p></section>')
        page.write('</body></html>')


def _orc_word_error_rate(
    cut_id: str,
    reference_segments: list[Segment],
    hypothesis_segments: list[Segment],
    *,
    greedy: bool = False,
) -> Any:
    reference_text = _siso_transcript(reference_segments)
    hypothesis_text = _siso_transcript(hypothesis_segments)
    if not reference_text.strip() or not hypothesis_text.strip():
        # MeetEval 0.4.3 fails its internal distance assertion when ORC receives
        # an empty side. In this degenerate case ORC reduces to ordinary WER:
        # an empty hypothesis is all deletions and an empty reference is all
        # insertions. This also covers cuts emptied by hallucination filtering.
        return wer.siso_word_error_rate(reference_text, hypothesis_text)

    hypothesis_speakers = tuple(
        dict.fromkeys(segment.speaker for segment in hypothesis_segments)
    )
    if len(hypothesis_speakers) == 1:
        # With one hypothesis stream, the ORC assignment is fixed and the
        # exact score reduces to ordinary SISO WER. Avoiding MeetEval's
        # multidimensional matcher here changes neither the score nor its
        # error decomposition, but reduces both runtime and memory to ordinary
        # Levenshtein complexity.
        result = wer.siso_word_error_rate(reference_text, hypothesis_text)
        return wer.OrcErrorRate(
            errors=result.errors,
            length=result.length,
            insertions=result.insertions,
            deletions=result.deletions,
            substitutions=result.substitutions,
            reference_self_overlap=None,
            hypothesis_self_overlap=None,
            assignment=(hypothesis_speakers[0],) * len(reference_segments),
        )

    scorer = wer.greedy_orc_word_error_rate if greedy else wer.orc_word_error_rate
    return scorer(
        _to_seglst(cut_id, reference_segments),
        _to_seglst(cut_id, hypothesis_segments),
    )


def _release_worker_heap() -> None:
    """Best-effort release of native matcher memory retained by glibc."""
    if os.name != "posix":
        return
    try:
        import ctypes

        malloc_trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if malloc_trim is None:
            return
        malloc_trim.argtypes = [ctypes.c_size_t]
        malloc_trim.restype = ctypes.c_int
        malloc_trim(0)
    except Exception:
        # malloc_trim is a glibc extension. Metrics must stay portable to
        # systems using another libc, where closing the pool still releases
        # all worker memory after the ORC phase.
        LOGGER.debug("Unable to trim the metric worker heap.", exc_info=True)


def _to_seglst(cut_id: str, segments: Iterable[Segment]) -> SegLST:
    return SegLST(
        [
            {
                "session_id": cut_id,
                "speaker": segment.speaker,
                "start_time": segment.start,
                "end_time": segment.end,
                "words": segment.words,
                "segment_index": segment.index,
            }
            for segment in segments
        ]
    )


def _merge_speaker_turns(segments: Iterable[Segment]) -> list[Segment]:
    merged: list[Segment] = []
    by_speaker: dict[str, list[Segment]] = {}
    for segment in segments:
        if segment.end <= segment.start:
            continue
        by_speaker.setdefault(segment.speaker, []).append(segment)

    for speaker_segments in by_speaker.values():
        current: Segment | None = None
        for segment in sorted(speaker_segments, key=lambda item: (item.start, item.end)):
            if current is None:
                current = segment
                continue
            if segment.start <= current.end:
                current = dataclasses.replace(
                    current,
                    end=max(current.end, segment.end),
                    words=f"{current.words} {segment.words}".strip(),
                    index=min(current.index, segment.index),
                )
            else:
                merged.append(current)
                current = segment
        if current is not None:
            merged.append(current)

    return sorted(merged, key=lambda item: (item.start, item.end, item.index))


def _rttm_speaker_id(speaker: str) -> str:
    """RTTM fields cannot contain whitespace."""
    return re.sub(r"\s+", "_", str(speaker).strip()) or "unknown_speaker"


def _to_rttm(session_id: str, segments: Iterable[Segment]) -> RTTM:
    return RTTM(
        [
            RTTMLine(
                filename=session_id,
                channel="1",
                begin_time=segment.start,
                duration=segment.end - segment.start,
                speaker_id=_rttm_speaker_id(segment.speaker),
            )
            for segment in segments
            if segment.end > segment.start
        ]
    )


def _to_der_uem(
    session_id: str,
    reference_segments: list[Segment],
    hypothesis_segments: list[Segment],
    *,
    begin_time: float | None = None,
    end_time: float | None = None,
) -> UEM | None:
    if begin_time is not None and end_time is not None:
        if end_time <= begin_time:
            return None
        return UEM([UEMLine(session_id, "1", begin_time, end_time)])

    boundaries = [
        boundary
        for segment in [*reference_segments, *hypothesis_segments]
        for boundary in (segment.start, segment.end)
    ]
    if not boundaries:
        return None
    begin_time = min(boundaries)
    end_time = max(boundaries)
    if end_time <= begin_time:
        return None
    return UEM([UEMLine(session_id, "1", begin_time, end_time)])


def _speaker_time(segments: Iterable[Segment]) -> float:
    return sum(max(0.0, segment.end - segment.start) for segment in segments)


def _clip_segments_to_window(
    segments: Iterable[Segment],
    *,
    begin_time: float,
    end_time: float,
) -> list[Segment]:
    clipped: list[Segment] = []
    for segment in segments:
        start = max(segment.start, begin_time)
        end = min(segment.end, end_time)
        if end <= start:
            continue
        clipped.append(dataclasses.replace(segment, start=start, end=end))
    return clipped


def _empty_der_result() -> DerResult:
    return DerResult(
        error_rate=None,
        errors=0.0,
        length=0.0,
        false_alarm=0.0,
        missed_speech=0.0,
        speaker_confusion=0.0,
    )


def _all_missed_der_result(reference_segments: Iterable[Segment]) -> DerResult:
    """Score every reference speaker second as missed speech."""
    reference_time = _speaker_time(reference_segments)
    return DerResult(
        error_rate=1.0 if reference_time else None,
        errors=reference_time,
        length=reference_time,
        false_alarm=0.0,
        missed_speech=reference_time,
        speaker_confusion=0.0,
    )


def _collar_scored_speaker_time(
    segments: Iterable[Segment],
    *,
    collar: float,
) -> float:
    return sum(
        max(0.0, segment.end - segment.start - 2 * collar)
        for segment in segments
    )


class MdEvalOutputError(RuntimeError):
    """Raised when md-eval-22.pl does not emit parseable DER statistics."""


def _md_eval_22_script_path() -> Path:
    executable = shutil.which("md-eval-22.pl")
    if executable:
        return Path(executable)
    module_path = Path(inspect.getfile(meeteval_md_eval)).resolve()
    bundled = module_path.with_name("md-eval-22.pl")
    if bundled.is_file():
        return bundled
    raise FileNotFoundError(
        "Could not find md-eval-22.pl in PATH or next to "
        f"{module_path}. Install the script or the MeetEval package data."
    )


def _md_eval_error_context(stdout: str, stderr: str, *, limit: int = 4000) -> str:
    parts = []
    if stdout.strip():
        parts.append(f"stdout:\n{stdout.strip()[-limit:]}")
    if stderr.strip():
        parts.append(f"stderr:\n{stderr.strip()[-limit:]}")
    return "\n".join(parts) or "md-eval-22.pl produced no output"


def _parse_md_eval_22_output(stdout: str, stderr: str = "") -> DerResult:
    fields = {
        "length": r"SCORED SPEAKER TIME\s*=\s*([0-9.]+)",
        "missed_speech": r"MISSED SPEAKER TIME\s*=\s*([0-9.]+)",
        "false_alarm": r"FALARM SPEAKER TIME\s*=\s*([0-9.]+)",
        "speaker_confusion": r"SPEAKER ERROR TIME\s*=\s*([0-9.]+)",
    }
    values: dict[str, float] = {}
    for field, pattern in fields.items():
        matches = re.findall(pattern, stdout)
        if not matches:
            raise MdEvalOutputError(
                "md-eval-22.pl did not emit a parseable "
                f"{field.replace('_', ' ')} field. "
                f"{_md_eval_error_context(stdout, stderr)}"
            )
        values[field] = float(matches[-1])

    errors = (
        values["false_alarm"]
        + values["missed_speech"]
        + values["speaker_confusion"]
    )
    length = values["length"]
    return DerResult(
        error_rate=errors / length if length else None,
        errors=errors,
        length=length,
        false_alarm=values["false_alarm"],
        missed_speech=values["missed_speech"],
        speaker_confusion=values["speaker_confusion"],
    )


def _run_md_eval_22(
    reference: RTTM,
    hypothesis: RTTM,
    *,
    collar: float,
    uem: UEM | None,
) -> DerResult:
    """Run md-eval-22.pl directly and parse its stdout without MeetEval's API."""
    script = _md_eval_22_script_path()
    with tempfile.TemporaryDirectory() as directory:
        directory_path = Path(directory)
        reference_path = directory_path / "reference.rttm"
        hypothesis_path = directory_path / "hypothesis.rttm"
        reference.dump(reference_path)
        hypothesis.dump(hypothesis_path)
        command = [
            "perl",
            str(script),
            "-c",
            str(collar),
            "-r",
            str(reference_path),
            "-s",
            str(hypothesis_path),
        ]
        if uem is not None:
            uem_path = directory_path / "score.uem"
            uem.dump(uem_path)
            command.extend(["-u", str(uem_path)])
        completed = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    if completed.returncode != 0:
        raise MdEvalOutputError(
            f"md-eval-22.pl exited with status {completed.returncode}. "
            f"{_md_eval_error_context(completed.stdout, completed.stderr)}"
        )
    return _parse_md_eval_22_output(completed.stdout, completed.stderr)


def _diarization_error_rate(
    cut_id: str,
    reference_segments: list[Segment],
    hypothesis_segments: list[Segment],
    *,
    der_collar: float,
    dscore_regions: bool,
    scoring_begin_time: float | None = None,
    scoring_end_time: float | None = None,
) -> DerResult:
    if scoring_begin_time is not None or scoring_end_time is not None:
        if scoring_begin_time is None or scoring_end_time is None:
            raise ValueError(
                "scoring_begin_time and scoring_end_time must be provided together."
            )
        if scoring_end_time <= scoring_begin_time:
            return _empty_der_result()
        reference_segments = _clip_segments_to_window(
            reference_segments,
            begin_time=scoring_begin_time,
            end_time=scoring_end_time,
        )
        hypothesis_segments = _clip_segments_to_window(
            hypothesis_segments,
            begin_time=scoring_begin_time,
            end_time=scoring_end_time,
        )

    reference_time = _speaker_time(reference_segments)
    hypothesis_time = _speaker_time(hypothesis_segments)

    if not reference_segments and not hypothesis_segments:
        return DerResult(
            error_rate=None,
            errors=0.0,
            length=0.0,
            false_alarm=0.0,
            missed_speech=0.0,
            speaker_confusion=0.0,
        )

    if not reference_segments:
        return DerResult(
            error_rate=None,
            errors=hypothesis_time,
            length=0.0,
            false_alarm=hypothesis_time,
            missed_speech=0.0,
            speaker_confusion=0.0,
        )

    if not hypothesis_segments:
        return DerResult(
            error_rate=1.0 if reference_time else None,
            errors=reference_time,
            length=reference_time,
            false_alarm=0.0,
            missed_speech=reference_time,
            speaker_confusion=0.0,
        )

    uem = None
    if dscore_regions:
        uem = _to_der_uem(
            MEETEVAL_DER_SESSION_ID,
            reference_segments,
            hypothesis_segments,
            begin_time=scoring_begin_time,
            end_time=scoring_end_time,
        )
    reference_rttm_segments = _merge_speaker_turns(reference_segments)
    hypothesis_rttm_segments = _merge_speaker_turns(hypothesis_segments)
    scored_after_collar = _collar_scored_speaker_time(
        reference_rttm_segments,
        collar=der_collar,
    )
    if scored_after_collar <= 0:
        LOGGER.warning(
            "Skipping DER for cut %r because reference speaker time after "
            "DER collar %.3fs is zero.",
            cut_id,
            der_collar,
        )
        return _empty_der_result()

    return _run_md_eval_22(
        _to_rttm(MEETEVAL_DER_SESSION_ID, reference_rttm_segments),
        _to_rttm(MEETEVAL_DER_SESSION_ID, hypothesis_rttm_segments),
        collar=der_collar,
        uem=uem,
    )


def diarization_error_rate(
    cut_id: str,
    reference_segments: list[Segment],
    hypothesis_segments: list[Segment],
    *,
    der_collar: float,
    scoring_begin_time: float | None = None,
    scoring_end_time: float | None = None,
) -> DerResult:
    """Compute mdeval DER by directly executing md-eval-22.pl."""
    return _diarization_error_rate(
        cut_id,
        reference_segments,
        hypothesis_segments,
        der_collar=der_collar,
        dscore_regions=False,
        scoring_begin_time=scoring_begin_time,
        scoring_end_time=scoring_end_time,
    )


def dscore_error_rate(
    cut_id: str,
    reference_segments: list[Segment],
    hypothesis_segments: list[Segment],
    *,
    der_collar: float,
    scoring_begin_time: float | None = None,
    scoring_end_time: float | None = None,
) -> DerResult:
    """Compute dscore-region DER by directly executing md-eval-22.pl."""
    return _diarization_error_rate(
        cut_id,
        reference_segments,
        hypothesis_segments,
        der_collar=der_collar,
        dscore_regions=True,
        scoring_begin_time=scoring_begin_time,
        scoring_end_time=scoring_end_time,
    )


def compute_cut_metrics(
    cut_id: str,
    reference_segments: list[Segment],
    hypothesis_segments: list[Segment],
    *,
    der_collar: float,
    tcpwer_collar: float,
    der_reference_segments: list[Segment] | None = None,
    der_hypothesis_segments: list[Segment] | None = None,
    der_scoring_begin_time: float | None = None,
    der_scoring_end_time: float | None = None,
    metrics: Iterable[str] = DEFAULT_METRICS,
) -> dict[str, Any]:
    selected_metrics = _validate_metrics(metrics)
    results: dict[str, Any] = {}

    for metric in selected_metrics:
        try:
            if metric in DER_METRICS:
                der_reference = (
                    der_reference_segments
                    if der_reference_segments is not None
                    else reference_segments
                )
                der_hypothesis = (
                    der_hypothesis_segments
                    if der_hypothesis_segments is not None
                    else hypothesis_segments
                )
                der_scorer = (
                    diarization_error_rate
                    if metric == "mdeval"
                    else dscore_error_rate
                )
                result = der_scorer(
                    cut_id,
                    der_reference,
                    der_hypothesis,
                    der_collar=der_collar,
                    scoring_begin_time=der_scoring_begin_time,
                    scoring_end_time=der_scoring_end_time,
                )
            elif metric == "wer":
                result = wer.siso_word_error_rate(
                    _siso_transcript(reference_segments),
                    _siso_transcript(hypothesis_segments),
                )
            elif metric == "cpwer":
                result = wer.cp_word_error_rate(
                    _to_seglst(cut_id, reference_segments),
                    _to_seglst(cut_id, hypothesis_segments),
                )
            elif metric in ("orcwer", "greedy_orcwer"):
                try:
                    result = _orc_word_error_rate(
                        cut_id,
                        reference_segments,
                        hypothesis_segments,
                        greedy=metric == "greedy_orcwer",
                    )
                finally:
                    _release_worker_heap()
            else:
                result = wer.time_constrained_minimum_permutation_word_error_rate(
                    _to_seglst(cut_id, reference_segments),
                    _to_seglst(cut_id, hypothesis_segments),
                    collar=tcpwer_collar,
                )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to compute {metric} for cut {cut_id!r}: {exc}"
            ) from exc
        results[metric] = result

    return results


def _validate_metrics(metrics: Iterable[str]) -> tuple[str, ...]:
    selected = tuple(dict.fromkeys(metrics))
    if not selected:
        raise ValueError("At least one metric must be selected.")
    unsupported = [metric for metric in selected if metric not in SUPPORTED_METRICS]
    if unsupported:
        raise ValueError(
            f"Unsupported metrics: {unsupported!r}. "
            f"Choose from {SUPPORTED_METRICS!r}."
        )
    return selected


def _load_cuts(path: Path, *, label: str) -> dict[str, Any]:
    cuts: dict[str, Any] = {}
    for cut in CutSet.from_file(path):
        cut_id = str(cut.id)
        if cut_id in cuts:
            raise ValueError(f"{label} manifest contains duplicate cut ID {cut_id!r}.")
        cuts[cut_id] = cut
    return cuts


def _evaluate_diarization_metric(
    metric: str,
    scorer: Callable[..., DerResult],
    reference_cuts: dict[str, Any],
    hypothesis_cuts: dict[str, Any],
    *,
    der_collar: float,
    hallucinated_hyp_indices: dict[str, set[int]] | None = None,
) -> tuple[list[dict[str, Any]], DerTotals]:
    """Compute one DER metric by directly running md-eval-22.pl per cut."""
    if metric not in DER_METRICS:
        raise ValueError(f"Expected a DER metric, got {metric!r}.")
    hallucinated_hyp_indices = hallucinated_hyp_indices or {}
    hallucinated_cut_ids = set(hallucinated_hyp_indices)
    if hallucinated_cut_ids:
        LOGGER.warning(
            "Scoring %d hallucinated hypothesis cuts as all-miss %s DER.",
            len(hallucinated_cut_ids),
            metric,
        )

    records: list[dict[str, Any]] = []
    totals = DerTotals()
    for cut_id, reference_cut in reference_cuts.items():
        language = cut_language(reference_cut)
        reference_segments = cut_to_segments(
            reference_cut, keep_empty_text=True, language=language,
        )
        forced_all_miss = cut_id in hallucinated_cut_ids
        scoring_error: str | None = None
        if forced_all_miss:
            result = _all_missed_der_result(reference_segments)
        else:
            hypothesis_segments = cut_to_segments(
                hypothesis_cuts[cut_id],
                keep_empty_text=True,
                language=language,
            )
            try:
                result = scorer(
                    cut_id,
                    reference_segments,
                    hypothesis_segments,
                    der_collar=der_collar,
                )
            except Exception as exc:
                scoring_error = f"{type(exc).__name__}: {exc}"
                LOGGER.warning(
                    "Skipping %s DER for cut %r: %s",
                    metric,
                    cut_id,
                    scoring_error,
                )
                result = _empty_der_result()
        totals.add(result)
        record = _result_record(cut_id, metric, result)
        if forced_all_miss:
            record["forced_all_miss"] = True
        if scoring_error is not None:
            record["scoring_failed"] = True
            record["scoring_error"] = scoring_error
        records.append(record)
    return records, totals


def evaluate_mdeval_directly(
    reference_cuts: dict[str, Any],
    hypothesis_cuts: dict[str, Any],
    *,
    der_collar: float,
    hallucinated_hyp_indices: dict[str, set[int]] | None = None,
) -> tuple[list[dict[str, Any]], DerTotals]:
    """Compute md-eval-22 DER by parsing direct Perl-script output."""
    return _evaluate_diarization_metric(
        "mdeval",
        diarization_error_rate,
        reference_cuts,
        hypothesis_cuts,
        der_collar=der_collar,
        hallucinated_hyp_indices=hallucinated_hyp_indices,
    )


def evaluate_dscore_directly(
    reference_cuts: dict[str, Any],
    hypothesis_cuts: dict[str, Any],
    *,
    der_collar: float,
    hallucinated_hyp_indices: dict[str, set[int]] | None = None,
) -> tuple[list[dict[str, Any]], DerTotals]:
    """Compute dscore-region DER by parsing direct Perl-script output."""
    return _evaluate_diarization_metric(
        "dscore",
        dscore_error_rate,
        reference_cuts,
        hypothesis_cuts,
        der_collar=der_collar,
        hallucinated_hyp_indices=hallucinated_hyp_indices,
    )


def _format_id_sample(ids: set[str], limit: int = 20) -> str:
    ordered = sorted(ids)
    displayed = ordered[:limit]
    suffix = f", ... ({len(ordered)} total)" if len(ordered) > limit else ""
    return ", ".join(repr(item) for item in displayed) + suffix


def validate_cut_ids(reference: dict[str, Any], hypothesis: dict[str, Any]) -> None:
    reference_ids = set(reference)
    hypothesis_ids = set(hypothesis)
    missing = reference_ids - hypothesis_ids
    extra = hypothesis_ids - reference_ids
    if missing or extra:
        messages = ["Reference and hypothesis cut ID sets differ."]
        if missing:
            messages.append(f"Missing in hypothesis: {_format_id_sample(missing)}.")
        if extra:
            messages.append(f"Extra in hypothesis: {_format_id_sample(extra)}.")
        raise ValueError(" ".join(messages))


def _result_record(cut_id: str, metric: str, result: Any) -> dict[str, Any]:
    if metric in DER_METRICS:
        return {
            "cut_id": cut_id,
            metric: result.error_rate,
            "errors": result.errors,
            "length": result.length,
            "false_alarm": result.false_alarm,
            "missed_speech": result.missed_speech,
            "speaker_confusion": result.speaker_confusion,
        }

    raw = dataclasses.asdict(result)
    record = {
        "cut_id": cut_id,
        metric: raw.pop("error_rate"),
        "errors": raw.pop("errors"),
        "length": raw.pop("length"),
        "insertions": raw.pop("insertions"),
        "deletions": raw.pop("deletions"),
        "substitutions": raw.pop("substitutions"),
    }
    record.update({key: value for key, value in raw.items() if value is not None})
    return record


def _overall_record(metric: str, totals: MetricTotals, num_cuts: int) -> dict[str, Any]:
    if metric in DER_METRICS:
        return {
            "scope": "overall",
            "cut_id": "__overall__",
            metric: totals.error_rate,
            "errors": totals.errors,
            "length": totals.length,
            "false_alarm": totals.false_alarm,
            "missed_speech": totals.missed_speech,
            "speaker_confusion": totals.speaker_confusion,
            "num_cuts": num_cuts,
        }

    return {
        "scope": "overall",
        "cut_id": "__overall__",
        metric: totals.error_rate,
        "errors": totals.errors,
        "length": totals.length,
        "insertions": totals.insertions,
        "deletions": totals.deletions,
        "substitutions": totals.substitutions,
        "num_cuts": num_cuts,
    }


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def _non_negative_int_field(
    record: dict[str, Any],
    field: str,
    *,
    path: Path,
    line_number: int,
) -> int:
    value = record.get(field)
    if isinstance(value, bool):
        value = None
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{path}:{line_number}: {field!r} must be a non-negative integer, "
            f"got {record.get(field)!r}."
        ) from exc
    if number < 0 or number != value:
        raise ValueError(
            f"{path}:{line_number}: {field!r} must be a non-negative integer, "
            f"got {record.get(field)!r}."
        )
    return number


def _non_negative_number_field(
    record: dict[str, Any],
    field: str,
    *,
    path: Path,
    line_number: int,
) -> float:
    value = record.get(field)
    if isinstance(value, bool):
        value = None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{path}:{line_number}: {field!r} must be a non-negative number, "
            f"got {record.get(field)!r}."
        ) from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(
            f"{path}:{line_number}: {field!r} must be a non-negative number, "
            f"got {record.get(field)!r}."
        )
    return number


def summarize_existing_results(output_dir: Path) -> dict[str, MetricTotals]:
    """Load whichever metric JSONL files exist and recompute micro-averages."""
    totals: dict[str, MetricTotals] = {}

    for metric in SUPPORTED_METRICS:
        path = output_dir / f"{metric}.jsonl"
        if not path.is_file():
            continue

        metric_totals = DerTotals() if metric in DER_METRICS else MetricTotals()
        overall_totals: DerTotals | MetricTotals | None = None
        per_cut_records = 0
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path}:{line_number}: invalid JSON: {exc.msg}."
                    ) from exc
                if not isinstance(record, dict):
                    raise ValueError(
                        f"{path}:{line_number}: expected a JSON object, "
                        f"got {type(record).__name__}."
                    )

                if metric in DER_METRICS:
                    errors = _non_negative_number_field(
                        record, "errors", path=path, line_number=line_number
                    )
                    length = _non_negative_number_field(
                        record, "length", path=path, line_number=line_number
                    )
                    false_alarm = _non_negative_number_field(
                        record, "false_alarm", path=path, line_number=line_number
                    )
                    missed_speech = _non_negative_number_field(
                        record, "missed_speech", path=path, line_number=line_number
                    )
                    speaker_confusion = _non_negative_number_field(
                        record,
                        "speaker_confusion",
                        path=path,
                        line_number=line_number,
                    )
                    component_errors = false_alarm + missed_speech + speaker_confusion
                    record_totals = DerTotals(
                        errors=errors,
                        length=length,
                        false_alarm=false_alarm,
                        missed_speech=missed_speech,
                        speaker_confusion=speaker_confusion,
                    )
                else:
                    errors = _non_negative_int_field(
                        record, "errors", path=path, line_number=line_number
                    )
                    length = _non_negative_int_field(
                        record, "length", path=path, line_number=line_number
                    )
                    insertions = _non_negative_int_field(
                        record, "insertions", path=path, line_number=line_number
                    )
                    deletions = _non_negative_int_field(
                        record, "deletions", path=path, line_number=line_number
                    )
                    substitutions = _non_negative_int_field(
                        record, "substitutions", path=path, line_number=line_number
                    )
                    component_errors = insertions + deletions + substitutions
                    record_totals = MetricTotals(
                        errors=errors,
                        length=length,
                        insertions=insertions,
                        deletions=deletions,
                        substitutions=substitutions,
                    )
                if not math.isclose(errors, component_errors):
                    raise ValueError(
                        f"{path}:{line_number}: errors={errors} does not equal "
                        f"component errors={component_errors}."
                    )
                if record.get("scope") == "overall":
                    if overall_totals is not None:
                        raise ValueError(
                            f"{path}:{line_number}: multiple overall records found."
                        )
                    overall_totals = record_totals
                    continue

                per_cut_records += 1
                metric_totals.errors += errors
                metric_totals.length += length
                if metric in DER_METRICS:
                    metric_totals.false_alarm += false_alarm
                    metric_totals.missed_speech += missed_speech
                    metric_totals.speaker_confusion += speaker_confusion
                else:
                    metric_totals.insertions += insertions
                    metric_totals.deletions += deletions
                    metric_totals.substitutions += substitutions

        if per_cut_records:
            totals[metric] = metric_totals
        elif overall_totals is not None:
            totals[metric] = overall_totals
        else:
            totals[metric] = metric_totals

    if not totals:
        expected = ", ".join(f"{metric}.jsonl" for metric in SUPPORTED_METRICS)
        raise FileNotFoundError(
            f"No metric result files found in {output_dir}. Expected at least "
            f"one of: {expected}."
        )
    return totals


def _evaluate_cut_task(task: CutEvaluationTask) -> CutEvaluationResult:
    """Compute every selected metric for one cut in a worker process."""
    records: dict[str, dict[str, Any]] = {}
    totals: dict[str, MetricTotals | DerTotals] = {}
    text_metrics = tuple(
        metric for metric in task.metrics if metric not in DER_METRICS
    )

    if text_metrics:
        text_results = compute_cut_metrics(
            task.cut_id,
            list(task.reference_segments),
            list(task.hypothesis_segments),
            der_collar=task.der_collar,
            tcpwer_collar=task.tcpwer_collar,
            metrics=text_metrics,
        )
        for metric, result in text_results.items():
            records[metric] = _result_record(task.cut_id, metric, result)
            metric_totals = MetricTotals()
            metric_totals.add(result)
            totals[metric] = metric_totals

    der_scorers = {
        "mdeval": diarization_error_rate,
        "dscore": dscore_error_rate,
    }
    for metric in DER_METRICS:
        if metric not in task.metrics:
            continue
        scoring_error: str | None = None
        if task.force_all_miss_der:
            result = _all_missed_der_result(task.der_reference_segments)
        else:
            try:
                result = der_scorers[metric](
                    task.cut_id,
                    list(task.der_reference_segments),
                    list(task.der_hypothesis_segments),
                    der_collar=task.der_collar,
                )
            except Exception as exc:
                scoring_error = f"{type(exc).__name__}: {exc}"
                result = _empty_der_result()

        record = _result_record(task.cut_id, metric, result)
        if task.force_all_miss_der:
            record["forced_all_miss"] = True
        if scoring_error is not None:
            record["scoring_failed"] = True
            record["scoring_error"] = scoring_error
        records[metric] = record
        metric_totals = DerTotals()
        metric_totals.add(result)
        totals[metric] = metric_totals

    return CutEvaluationResult(task.cut_id, records, totals)


def _evaluate_cut_tasks(
    tasks: list[CutEvaluationTask],
    *,
    metric_workers: int,
) -> list[CutEvaluationResult]:
    if metric_workers <= 0:
        raise ValueError(
            f"metric_workers must be a positive integer, got {metric_workers!r}."
        )
    if not tasks:
        return []
    if len(tasks) <= 1 or metric_workers == 1:
        return [_evaluate_cut_task(task) for task in tasks]

    worker_count = min(metric_workers, len(tasks))
    metrics = ", ".join(tasks[0].metrics)
    LOGGER.info(
        "Computing %s for %d cuts with %d worker processes.",
        metrics,
        len(tasks),
        worker_count,
    )
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        return list(executor.map(_evaluate_cut_task, tasks, chunksize=1))


def _task_with_metrics(
    task: CutEvaluationTask,
    metrics: tuple[str, ...],
) -> CutEvaluationTask:
    """Keep only data consumed by one metric phase to reduce worker IPC."""
    has_text_metric = any(metric not in DER_METRICS for metric in metrics)
    has_der_metric = any(metric in DER_METRICS for metric in metrics)
    return dataclasses.replace(
        task,
        reference_segments=task.reference_segments if has_text_metric else (),
        hypothesis_segments=task.hypothesis_segments if has_text_metric else (),
        der_reference_segments=(
            task.der_reference_segments if has_der_metric else ()
        ),
        der_hypothesis_segments=(
            task.der_hypothesis_segments if has_der_metric else ()
        ),
        metrics=metrics,
        force_all_miss_der=task.force_all_miss_der if has_der_metric else False,
    )


def evaluate(
    reference_path: Path,
    hypothesis_path: Path,
    output_dir: Path,
    *,
    der_collar: float,
    tcpwer_collar: float,
    metrics: Iterable[str] = DEFAULT_METRICS,
    lang: str = "auto",
    normalization: str = "mlc-slm",
    empty_overlong_hyp: bool = False,
    filter_hallucinated_hyp: bool = False,
    ignore_miss: bool = False,
    ignore_cuts: Path | None = None,
    metric_workers: int = DEFAULT_METRIC_WORKERS,
    orcwer_workers: int = DEFAULT_ORCWER_WORKERS,
    wer_report: bool = False,
) -> dict[str, MetricTotals | DerTotals]:
    validate_normalization(normalization, lang)
    selected_metrics = _validate_metrics(metrics)
    if not isinstance(metric_workers, int) or isinstance(metric_workers, bool):
        raise ValueError(
            f"metric_workers must be a positive integer, got {metric_workers!r}."
        )
    if metric_workers <= 0:
        raise ValueError(
            f"metric_workers must be a positive integer, got {metric_workers!r}."
        )
    if not isinstance(orcwer_workers, int) or isinstance(orcwer_workers, bool):
        raise ValueError(
            f"orcwer_workers must be a positive integer, got {orcwer_workers!r}."
        )
    if orcwer_workers <= 0:
        raise ValueError(
            f"orcwer_workers must be a positive integer, got {orcwer_workers!r}."
        )
    text_metrics = tuple(
        metric for metric in selected_metrics if metric not in DER_METRICS
    )
    der_metrics = tuple(
        metric for metric in selected_metrics if metric in DER_METRICS
    )
    reference_cuts = _load_cuts(reference_path, label="Reference")
    hypothesis_cuts = _load_cuts(hypothesis_path, label="Hypothesis")
    validate_cut_ids(reference_cuts, hypothesis_cuts)
    if ignore_miss:
        skipped_cut_ids = {
            cut_id for cut_id, cut in hypothesis_cuts.items()
            if not cut.supervisions
        }
        if ignore_cuts is not None:
            skipped_cut_ids.update(
                cut_id
                for cut_id, cut in _load_cuts(ignore_cuts, label="Ignore").items()
                if not cut.supervisions
            )
        skipped_cut_ids.intersection_update(reference_cuts)
        reference_cuts = {
            cut_id: cut for cut_id, cut in reference_cuts.items()
            if cut_id not in skipped_cut_ids
        }
        hypothesis_cuts = {
            cut_id: cut for cut_id, cut in hypothesis_cuts.items()
            if cut_id not in skipped_cut_ids
        }
        LOGGER.warning(
            "Skipping %d cuts with empty supervisions in hypothesis or "
            "--ignore-cuts (--ignore-miss).",
            len(skipped_cut_ids),
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    language_override = LANGUAGE_CHOICES[lang]
    languages = {
        cut_id: cut_language(cut) if language_override is None else language_override
        for cut_id, cut in reference_cuts.items()
    }
    if normalization in ENGLISH_NORMALIZATIONS:
        for cut_id, language in languages.items():
            if language not in {"", "English"}:
                raise ValueError(
                    f"cut {cut_id!r}: {normalization} supports English only, "
                    f"but reference language is {language!r}."
                )
        # English-only protocols treat unlabelled Latin text as English.
        languages = dict.fromkeys(languages, "English")
    character_cuts = sum(
        language in {"Japanese", "Korean", "Thai", "Chinese"}
        for language in languages.values()
    )
    LOGGER.info(
        "Normalization=%s (lang=%s): %d character-scored cuts, %d word-scored cuts. "
        "WER/cpWER/tcpWER output names also include CER/cpCER/tcpCER for character-scored languages.",
        normalization, lang, character_cuts, len(languages) - character_cuts,
    )
    hallucinated_hyp_indices: dict[str, set[int]] = {}
    hallucinated_hyp_records: list[dict[str, Any]] = []
    if filter_hallucinated_hyp:
        hallucinated_hyp_indices, hallucinated_hyp_records = (
            detect_hallucinated_hypotheses(
                hypothesis_cuts, languages=languages, normalization=normalization,
            )
        )
        _write_jsonl(output_dir / "hallucinated_hyp.jsonl", hallucinated_hyp_records)
        LOGGER.warning(
            "Filtered %d hallucinated hypothesis supervisions across %d cuts. "
            "Details: %s",
            len(hallucinated_hyp_records),
            len(hallucinated_hyp_indices),
            output_dir / "hallucinated_hyp.jsonl",
        )

    records = {metric: [] for metric in selected_metrics}
    totals = {
        metric: DerTotals() if metric in DER_METRICS else MetricTotals()
        for metric in records
    }
    hallucinated_cut_ids = set(hallucinated_hyp_indices)
    if hallucinated_cut_ids:
        for metric in der_metrics:
            LOGGER.warning(
                "Scoring %d hallucinated hypothesis cuts as all-miss %s DER.",
                len(hallucinated_cut_ids),
                metric,
            )

    tasks: list[CutEvaluationTask] = []
    for cut_id, reference_cut in reference_cuts.items():
        hypothesis_cut = hypothesis_cuts[cut_id]
        language = languages[cut_id]
        if text_metrics or wer_report:
            reference_segments = cut_to_segments(
                reference_cut, language=language, normalization=normalization,
            )
            if empty_overlong_hyp:
                is_overlong, token_count, estimated_duration, cut_duration = (
                    overlong_hypothesis_stats(
                        hypothesis_cut, language=language, normalization=normalization,
                    )
                )
            else:
                is_overlong = False

            if is_overlong:
                ratio = estimated_duration / cut_duration if cut_duration else math.inf
                LOGGER.warning(
                    "Clearing overlong hypothesis for cut %r: tokens=%d, "
                    "estimated_duration=%.3fs, cut_duration=%.3fs, ratio=%s.",
                    cut_id,
                    token_count,
                    estimated_duration,
                    cut_duration,
                    "inf" if math.isinf(ratio) else f"{ratio:.3f}",
                )
                hypothesis_segments = []
            else:
                hypothesis_segments = cut_to_segments(
                    hypothesis_cut,
                    skip_indices=hallucinated_hyp_indices.get(cut_id),
                    language=language,
                    normalization=normalization,
                )
        else:
            reference_segments = []
            hypothesis_segments = []

        force_all_miss_der = cut_id in hallucinated_cut_ids
        if der_metrics:
            der_reference_segments = cut_to_segments(
                reference_cut,
                keep_empty_text=True,
                language=language,
                normalization=normalization,
            )
            der_hypothesis_segments = (
                []
                if force_all_miss_der
                else cut_to_segments(
                    hypothesis_cut, keep_empty_text=True, language=language,
                    normalization=normalization,
                )
            )
        else:
            der_reference_segments = []
            der_hypothesis_segments = []

        tasks.append(
            CutEvaluationTask(
                cut_id=cut_id,
                reference_segments=tuple(reference_segments),
                hypothesis_segments=tuple(hypothesis_segments),
                der_reference_segments=tuple(der_reference_segments),
                der_hypothesis_segments=tuple(der_hypothesis_segments),
                metrics=selected_metrics,
                der_collar=der_collar,
                tcpwer_collar=tcpwer_collar,
                force_all_miss_der=force_all_miss_der,
            )
        )

    # Workers only need the compact Segment tuples above. Drop the original
    # Lhotse objects before forking so every process does not inherit the two
    # complete manifests as part of its baseline address space.
    del reference_cuts, hypothesis_cuts
    _release_worker_heap()

    # Bound ORC concurrency independently of the general pool, including the
    # greedy matcher: it avoids exact ORC's multiplicative DP state space but
    # can still require substantial memory on long cuts. Each ORC variant runs
    # after the preceding pool has exited so their memory peaks do not overlap.
    metric_phases: list[tuple[tuple[str, ...], int]] = []
    orc_metrics = ("greedy_orcwer", "orcwer")
    non_orc_metrics = tuple(
        metric for metric in selected_metrics if metric not in orc_metrics
    )
    if non_orc_metrics:
        metric_phases.append((non_orc_metrics, metric_workers))
    for metric in orc_metrics:
        if metric in selected_metrics:
            metric_phases.append(
                ((metric,), min(metric_workers, orcwer_workers))
            )

    for phase_metrics, phase_workers in metric_phases:
        phase_tasks = [
            _task_with_metrics(task, phase_metrics)
            for task in tasks
        ]
        cut_results = _evaluate_cut_tasks(
            phase_tasks,
            metric_workers=phase_workers,
        )
        for cut_result in cut_results:
            for metric in phase_metrics:
                record = cut_result.records[metric]
                records[metric].append(record)
                totals[metric].add(cut_result.totals[metric])
                if record.get("scoring_failed"):
                    LOGGER.warning(
                        "Skipping %s DER for cut %r: %s",
                        metric,
                        cut_result.cut_id,
                        record["scoring_error"],
                    )

    for metric, metric_records in records.items():
        output_records = [
            *metric_records,
            _overall_record(metric, totals[metric], len(metric_records)),
        ]
        for record in output_records:
            record.update(normalization=normalization, lang=lang)
            if record.get("scope") != "overall":
                record["language"] = languages[record["cut_id"]]
        _write_jsonl(
            output_dir / f"{metric}.jsonl",
            output_records,
        )

    if wer_report:
        write_wer_report(tasks, output_dir, languages, normalization=normalization)

    return totals


def _non_negative_finite_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from exc
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("value must be finite and non-negative")
    return number


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected a positive integer, got {value!r}"
        ) from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute per-cut and overall mdeval DER, dscore DER, WER, cpWER, "
            "greedy ORC-WER, and tcpWER, with optional exact ORC-WER. "
            "Reference language automatically selects normalization: Chinese legacy; "
            "Japanese/Korean/Thai MLC-SLM character scoring; other languages MLC-SLM word scoring. "
            "Metric filenames remain unchanged for CER variants."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ref", type=Path, help="Reference Lhotse cuts manifest.")
    parser.add_argument("--hyp", type=Path, help="Hypothesis Lhotse cuts manifest.")
    parser.add_argument(
        "--normalization", choices=NORMALIZATION_CHOICES, default="mlc-slm",
        help=(
            "Text scoring protocol applied identically to reference and hypothesis. "
            "mlc-slm: multilingual rules with legacy Chinese normalization. "
            "chime8: official NOTSOFAR/CHiME-8 English rules, including tag removal, "
            "contractions, numbers and filler normalization; requires --lang en or auto. "
            "kaldi-ami: Lhotse AMI Kaldi-style uppercase/punctuation normalization, "
            "preserving fillers, contractions and digits, with MM-HMM/UH-HUH/OK exceptions. "
            "This selects text rules only, not the Kaldi sclite/asclite scoring backend. "
            "With chime8 or kaldi-ami and --lang auto, unlabelled Latin text is treated as English; "
            "detected non-English reference languages are rejected."
        ),
    )
    parser.add_argument(
        "--lang",
        choices=tuple(LANGUAGE_CHOICES),
        default="auto",
        help=(
            "Normalization language for ALL reference and hypothesis cuts; overrides "
            "reference metadata, cut IDs and script detection. "
            "auto: infer from reference; zh: Chinese legacy; "
            "ja/ko/th: Japanese/Korean/Thai character scoring; "
            "en: English; fr/fr-ca: French/Canadian French; de: German; it: Italian; "
            "pt/pt-br: Portuguese/Brazilian Portuguese; ru: Russian; "
            "es/es-mx: Spanish/Mexican Spanish; tl: Tagalog; tr: Turkish; "
            "ur: Urdu; vi: Vietnamese. In mlc-slm mode, non-Chinese choices preserve digits. "
            "generic: force MLC-SLM word normalization without language inference. "
            "In chime8/kaldi-ami modes only en/auto are accepted; "
            "chime8 applies CHiME-8 number rules, kaldi-ami preserves digits."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Directory for the selected per-cut metric JSONL files. "
            "Defaults to the directory containing --hyp."
        ),
    )
    parser.add_argument(
        "--der-collar",
        type=_non_negative_finite_float,
        default=0.25,
        help="DER collar in seconds used by both mdeval and dscore.",
    )
    parser.add_argument(
        "--tcpwer-collar",
        type=_non_negative_finite_float,
        default=5.0,
        help="Time collar in seconds used by tcpWER.",
    )
    parser.add_argument(
        "--metric-workers",
        "--workers",
        "--num-workers",
        type=_positive_int,
        default=DEFAULT_METRIC_WORKERS,
        help=(
            "Maximum cut-level worker processes. Non-ORC metrics use this "
            "many workers; it also caps --orcwer-workers for both greedy "
            "and exact ORC-WER. Use 1 for fully "
            "sequential evaluation."
        ),
    )
    parser.add_argument(
        "--orcwer-workers",
        "--orc-workers",
        type=_positive_int,
        default=DEFAULT_ORCWER_WORKERS,
        help=(
            "Maximum worker processes for each of greedy and exact ORC-WER. "
            "Each runs in a separate phase/pool and releases retained native "
            "heap after every cut. "
            "Raise this for more ORC speed or lower it to reduce peak memory."
        ),
    )
    parser.add_argument(
        "--metrics",
        "--metric",
        nargs="+",
        choices=SUPPORTED_METRICS,
        default=list(DEFAULT_METRICS),
        help=(
            "Metrics to compute. Specify one or more values. greedy_orcwer "
            "uses greedy assignment and is enabled by default; orcwer uses "
            "exact assignment and must be selected explicitly."
        ),
    )
    parser.add_argument(
        "--ignore-miss",
        action="store_true",
        help=(
            "Skip cuts with empty hypothesis supervisions for all metrics, "
            "excluding them from overall scores."
        ),
    )
    parser.add_argument(
        "--ignore-cuts",
        type=Path,
        help=(
            "With --ignore-miss, additionally skip cut IDs whose supervisions "
            "are empty in this Lhotse cuts manifest (supports .jsonl.gz). "
            "Entries with non-empty supervisions are not ignored."
        ),
    )
    parser.add_argument(
        "--empty-overlong-hyp",
        "--filter-overlong-hyp",
        action="store_true",
        help=(
            "Clear all hypothesis supervisions in a cut when its normalized "
            "token count, estimated at 0.2 seconds per token, is at least "
            "10 times longer than cut.duration."
        ),
    )
    parser.add_argument(
        "--filter-hallucinated-hyp",
        action="store_true",
        help=(
            "Drop only obviously hallucinated hypothesis supervisions before "
            "text evaluation; mdeval and dscore score every affected cut as "
            "all miss. The detector uses conservative token-duration, "
            "text repetition, repeated timestamps, exact-span speaker-overlap, "
            "and cut-level speaker-count rules, not "
            "WER/insertions. Details are written to "
            "hallucinated_hyp.jsonl in --output-dir."
        ),
    )
    parser.add_argument(
        "--report-existing",
        "--summarize-existing",
        action="store_true",
        help=(
            "Skip evaluation, load any existing metric JSONL files "
            "from --output-dir, and print their micro-averages."
        ),
    )
    parser.add_argument(
        "--wer-report", action="store_true",
        help="Write wer_report.html and wer_report.jsonl with per-cut SISO WER edit alignments.",
    )
    args = parser.parse_args()
    if args.wer_report and args.report_existing:
        parser.error("--wer-report requires --ref and --hyp; cannot use --report-existing")
    try:
        validate_normalization(args.normalization, args.lang)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.report_existing:
        if args.ref is None:
            parser.error("--ref is required unless --report-existing is set")
        if args.hyp is None:
            parser.error("--hyp is required unless --report-existing is set")
    if args.output_dir is None:
        if args.hyp is None:
            parser.error("--output-dir is required when --hyp is not provided")
        args.output_dir = args.hyp.parent
    return args


def _format_overall(metric: str, totals: MetricTotals) -> str:
    score = "n/a" if totals.error_rate is None else f"{totals.error_rate:.6f}"
    if isinstance(totals, DerTotals):
        return (
            f"{metric}: {score} "
            f"(errors={totals.errors:.3f}s, length={totals.length:.3f}s, "
            f"false_alarm={totals.false_alarm:.3f}s, "
            f"missed_speech={totals.missed_speech:.3f}s, "
            f"speaker_confusion={totals.speaker_confusion:.3f}s)"
        )
    return (
        f"{metric}: {score} "
        f"(errors={totals.errors}, length={totals.length}, "
        f"insertions={totals.insertions}, deletions={totals.deletions}, "
        f"substitutions={totals.substitutions})"
    )


def main() -> None:
    args = parse_args()
    if args.report_existing:
        totals = summarize_existing_results(args.output_dir)
    else:
        totals = evaluate(
            args.ref,
            args.hyp,
            args.output_dir,
            der_collar=args.der_collar,
            tcpwer_collar=args.tcpwer_collar,
            metrics=args.metrics,
            lang=args.lang,
            normalization=args.normalization,
            empty_overlong_hyp=args.empty_overlong_hyp,
            filter_hallucinated_hyp=args.filter_hallucinated_hyp,
            ignore_miss=args.ignore_miss,
            ignore_cuts=args.ignore_cuts,
            metric_workers=args.metric_workers,
            orcwer_workers=args.orcwer_workers,
            wer_report=args.wer_report,
        )
    labels = {
        "mdeval": "DER (md-eval-22)",
        "dscore": "DER (dscore)",
        "wer": "WER",
        "cpwer": "cpWER",
        "greedy_orcwer": "Greedy ORC-WER",
        "orcwer": "ORC-WER",
        "tcpwer": "tcpWER",
    }
    for metric, metric_totals in totals.items():
        print(_format_overall(labels[metric], metric_totals))
    if args.report_existing:
        print(f"Loaded per-cut metrics from: {args.output_dir}")
    else:
        print(f"Normalization: {args.normalization} (lang={args.lang})")
        print(f"Saved per-cut metrics to: {args.output_dir}")


if __name__ == "__main__":
    main()
