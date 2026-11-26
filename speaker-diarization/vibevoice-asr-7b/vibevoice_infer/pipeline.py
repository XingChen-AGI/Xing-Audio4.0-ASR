"""Concurrent audio preparation, token packing, chunking and ordered output.

Each rank owns a complete vLLM replica. Full-cut decoding overlaps bounded audio
prefetch with generation; failures are isolated by splitting packed batches.
All imports required for CLI help are from Python's standard library.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import shutil
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

from .audio_io import resample_audio as _resample_audio
from .data_types import (
    DistributedContext, WaveItem, HypothesisSegment, RawModelOutput,
    InferenceChunk, FullCutInferenceItem, LoadedFullCutItem,
    PrefetchResult, PrefetchStats, ChunkInferenceError, _BatchItemInferenceError,
    Runtime,
)
from .distributed import initialize_distributed
from .recovery import validate_generation_args
from .vllm_runtime import (
    load_runtime, model_input_length, render_model_input, transcribe_waveform_batch,
)


LOG = logging.getLogger("vibevoice_data_parallel_infer")
FULL_CUT_INFERENCE = "full-cut"
CHUNK_INFERENCE = "chunk"
INFERENCE_MODES = (FULL_CUT_INFERENCE, CHUNK_INFERENCE, "full")


def transcribe_waveform(runtime, audio, *, duration, args, raw_outputs=None):
    raw = []
    try:
        result = transcribe_waveform_batch(
            runtime, [audio], durations=[duration], args=args, raw_outputs=raw,
        )[0]
        if isinstance(result, Exception):
            raise result
        return result
    finally:
        if raw_outputs is not None and raw:
            raw_outputs.append(RawModelOutput(0, 1, 0.0, float(duration), raw[0]))


def input_mode(args: argparse.Namespace) -> str:
    if getattr(args, "ms_swift_jsonl", None):
        return "ms-swift"
    return "lhotse" if args.cuts else "kaldi"


def inference_mode(args: argparse.Namespace) -> str:
    """Return a validated decode mode, including for hand-built Namespaces."""

    value = str(getattr(args, "inference_mode", FULL_CUT_INFERENCE))
    if value not in INFERENCE_MODES:
        raise ValueError(
            f"--inference-mode must be one of {INFERENCE_MODES}, got {value!r}."
        )
    return FULL_CUT_INFERENCE if value == "full" else value


def source_path(args: argparse.Namespace) -> Path:
    value = args.cuts or args.wav_scp or args.wav_list
    assert value
    return Path(value).expanduser()


def resolve_output_path(args: argparse.Namespace) -> Path:
    if args.output:
        return Path(args.output).expanduser()
    source = source_path(args)
    if input_mode(args) == "lhotse":
        return source.parent / "cuts_hyp.jsonl.gz"
    return source.with_suffix(".stm")


def output_mode(output_path: Path) -> str:
    return "lhotse" if output_path.name.endswith((".jsonl", ".jsonl.gz")) else "kaldi"


def result_shard_path(output_path: Path, context: DistributedContext, mode: str) -> Path:
    if mode == "lhotse" and output_mode(output_path) != "lhotse":
        output_path = output_path.with_suffix(".jsonl.gz")
    suffix = f".rank-{context.rank:04d}-of-{context.world_size:04d}"
    if output_path.name.endswith(".jsonl.gz"):
        name = output_path.name[: -len(".jsonl.gz")] + suffix + ".jsonl.gz"
    elif output_path.name.endswith(".jsonl"):
        name = output_path.name[: -len(".jsonl")] + suffix + ".jsonl"
    else:
        name = output_path.stem + suffix + output_path.suffix
    return output_path.with_name(name)


def rttm_output_path(output_path: Path) -> Path:
    if output_path.name.endswith(".jsonl.gz"):
        return output_path.with_name(output_path.name[:-len(".jsonl.gz")] + ".rttm")
    return output_path.with_suffix(".rttm")


def error_shard_path(output_path: Path, context: DistributedContext) -> Path:
    return output_path.with_name(
        f".{output_path.name}.rank-{context.rank:04d}-of-{context.world_size:04d}.errors.jsonl"
    )


def raw_output_path(output_path: Path) -> Path:
    return output_path.parent / "raw.jsonl"


def raw_output_shard_path(
    output_path: Path,
    context: DistributedContext,
) -> Path:
    return output_path.parent / (
        f".raw.jsonl.rank-{context.rank:04d}-of-{context.world_size:04d}.jsonl"
    )


def temporary_output_path(output_path: Path) -> Path:
    """Keep the recognizable output suffix so Lhotse selects the right writer."""
    if output_path.name.endswith(".jsonl.gz"):
        base = output_path.name[: -len(".jsonl.gz")]
        return output_path.with_name(f".{base}.tmp-{os.getpid()}.jsonl.gz")
    return output_path.with_name(f".{output_path.stem}.tmp-{os.getpid()}{output_path.suffix}")


@contextmanager
def open_raw_output_shard(path: Path | None) -> Iterator[Any]:
    """Atomically publish a rank-local raw JSONL shard when enabled."""

    if path is None:
        yield None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as output:
            yield output
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_raw_model_outputs(
    output: Any,
    *,
    source_id: str,
    raw_outputs: Sequence[RawModelOutput],
) -> None:
    if output is None:
        return
    for item in raw_outputs:
        output.write(
            json.dumps(
                {
                    "source_id": str(source_id),
                    "chunk_index": int(item.chunk_index),
                    "num_chunks": int(item.num_chunks),
                    "start": float(item.start),
                    "duration": float(item.duration),
                    "raw_output": item.raw_output,
                },
                ensure_ascii=False,
            )
            + "\n"
        )


def validate_args(args: argparse.Namespace) -> None:
    validate_generation_args(args)
    if getattr(args, "resume", False):
        if not getattr(args, "ms_swift_jsonl", None):
            raise ValueError("--resume requires --ms-swift-jsonl")
        if args.overwrite:
            raise ValueError("--resume and --overwrite are mutually exclusive")
    decode_mode = inference_mode(args)
    if args.backend != "vllm":
        raise ValueError("VibeVoice inference requires --backend vllm")
    if args.vllm_tensor_parallel_size != 1 and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("torchrun uses one vLLM replica per GPU; use a single process for tensor parallelism")
    if args.ms_swift_jsonl and args.context_info:
        raise ValueError("ms-swift input preserves the dataset prompt; --context-info is unsupported")
    if args.vllm_tensor_parallel_size < 1:
        raise ValueError("--vllm-tensor-parallel-size must be positive")
    if not 0 < args.vllm_gpu_memory_utilization < 1:
        raise ValueError("--vllm-gpu-memory-utilization must be in (0, 1)")
    if getattr(args, "ms_swift_jsonl", None):
        if getattr(args, "rttm", False):
            raise ValueError("--rttm requires parsed Kaldi/Lhotse output; --ms-swift-jsonl only outputs raw text")
        if decode_mode != FULL_CUT_INFERENCE:
            raise ValueError("ms-swift input requires full-cut mode to preserve training slices")
        if args.prompt or args.parse_first_line_only:
            raise ValueError("ms-swift input preserves the dataset prompt and raw text; prompt/parse overrides are unsupported")
        if not args.output or not args.output.endswith(".jsonl"):
            raise ValueError("ms-swift input requires --output ending in .jsonl")
        if args.num_candidates < 1 or (args.num_candidates > 1 and args.decoding != "sample"):
            raise ValueError("--num-candidates must be positive; multiple candidates require --decoding sample")
    elif getattr(args, "num_candidates", 1) != 1:
        raise ValueError("--num-candidates is only supported with --ms-swift-jsonl")
    if args.max_length <= 0:
        raise ValueError("--max-length must be positive.")
    if getattr(args, "max_batch_input_tokens", 0) < 0:
        raise ValueError("--max-batch-input-tokens must be non-negative.")
    if decode_mode == FULL_CUT_INFERENCE and getattr(args, "batch_size", 1) <= 0:
        raise ValueError("--batch-size must be positive in full-cut mode.")
    loader_workers = int(getattr(args, "loader_workers", 0))
    if loader_workers < 0:
        raise ValueError("--loader-workers must be non-negative.")
    if int(getattr(args, "prefetch_items", 0)) < 0:
        raise ValueError("--prefetch-items must be non-negative.")
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-token must be positive.")
    if int(getattr(args, "max_new_token_offset", 200)) < 0:
        raise ValueError("--max-new-token-offset must be non-negative.")
    if not math.isfinite(args.temperature) or not 0 <= args.temperature <= 2:
        raise ValueError("--temperature must be in [0, 2].")
    if args.top_p is not None and (not math.isfinite(args.top_p) or not 0 < args.top_p <= 1):
        raise ValueError("--top-p must be in (0, 1].")
    if args.top_k is not None and (not isinstance(args.top_k, int) or args.top_k < -1):
        raise ValueError("--top-k must be -1, 0, or a positive integer.")
    if decode_mode == CHUNK_INFERENCE and (
        not math.isfinite(args.chunk_duration_seconds)
        or args.chunk_duration_seconds <= 0
    ):
        raise ValueError(
            "--chunk-duration-seconds must be positive and finite in chunk mode."
        )
    if decode_mode == CHUNK_INFERENCE and getattr(args, "chunk_batch_size", 1) <= 0:
        raise ValueError("--chunk-batch-size must be positive in chunk mode.")
    if decode_mode == CHUNK_INFERENCE and getattr(args, "energy", False):
        for name, default, allow_zero in (
            ("energy_search_window_seconds", 5.0, True),
            ("energy_window_seconds", 0.1, False),
            ("energy_min_tail_seconds", 0.0, True),
        ):
            value = getattr(args, name, default)
            if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
                requirement = "non-negative" if allow_zero else "positive"
                raise ValueError(
                    f"--{name.replace('_', '-')} must be {requirement} and finite "
                    "when --energy is enabled in chunk mode."
                )
    if not math.isfinite(args.shard_wait_timeout_seconds) or args.shard_wait_timeout_seconds <= 0:
        raise ValueError("--shard-wait-timeout-seconds must be positive.")


def _iter_data_lines(path: Path) -> Iterator[tuple[int, str]]:
    with path.open("r", encoding="utf-8") as source:
        for line_number, raw_line in enumerate(source, start=1):
            text = raw_line.strip()
            if text and not text.startswith("#") and not text.startswith(";;"):
                yield line_number, text


def _resolve_local_audio_path(spec: str, *, base_dir: Path, line_number: int) -> str:
    value = spec.strip()
    if not value:
        raise ValueError(f"line {line_number}: audio path is empty.")
    if value.endswith("|") or value.startswith("|"):
        raise ValueError(
            f"line {line_number}: Kaldi pipe commands are not supported ({value!r}). "
            "Materialize them as local files first."
        )
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return str(path.resolve(strict=False))


def iter_wave_items(path: Path, *, wav_scp: bool) -> Iterator[WaveItem]:
    """Read a local-file Kaldi ``wav.scp`` or path-list input lazily."""
    seen_ids: set[str] = set()
    item_index = 0
    for line_number, line in _iter_data_lines(path):
        if wav_scp:
            pieces = line.split(maxsplit=1)
            if len(pieces) != 2:
                raise ValueError(
                    f"{path}:{line_number}: wav.scp rows must be '<utt-id> <local-audio-path>'."
                )
            utterance_id, audio_spec = pieces
        else:
            pieces = line.split(maxsplit=1)
            # A one-column path may contain spaces.  If there are multiple
            # tokens, an existing full-path row wins; otherwise the row uses
            # the unambiguous '<utt-id> <path>' form.
            whole_path = _resolve_local_audio_path(line, base_dir=path.parent, line_number=line_number)
            if len(pieces) == 1 or Path(whole_path).is_file():
                audio_spec = line
                # STM identifiers cannot contain whitespace. Keep a single
                # path-only row convenient even when its basename has spaces.
                utterance_id = "_".join(Path(audio_spec).stem.split())
            else:
                utterance_id, audio_spec = pieces
        if not utterance_id or any(char.isspace() for char in utterance_id):
            raise ValueError(f"{path}:{line_number}: invalid utterance ID {utterance_id!r}.")
        if utterance_id in seen_ids:
            raise ValueError(f"{path}:{line_number}: duplicate utterance ID {utterance_id!r}.")
        seen_ids.add(utterance_id)
        yield WaveItem(
            index=item_index,
            utterance_id=utterance_id,
            audio_path=_resolve_local_audio_path(audio_spec, base_dir=path.parent, line_number=line_number),
        )
        item_index += 1


def _mono_audio(audio: Any, *, mode: str) -> Any:
    import numpy as np

    array = np.asarray(audio, dtype=np.float32)
    array = np.squeeze(array)
    if array.ndim == 1:
        result = array
    elif array.ndim == 2:
        result = array.mean(axis=0) if mode == "mixdown" else array[0]
    else:
        raise ValueError(f"Expected a 1-D or 2-D waveform, got shape {array.shape}.")
    result = np.asarray(result, dtype=np.float32).reshape(-1)
    if not result.size:
        raise ValueError("Audio contains no samples.")
    return result


def _timed_full_cut_load(
    source: Any,
    loader: Callable[[Any], LoadedFullCutItem],
) -> PrefetchResult:
    started = time.perf_counter()
    try:
        return PrefetchResult(
            source=source,
            loaded=loader(source),
            error=None,
            load_seconds=time.perf_counter() - started,
        )
    except Exception as exc:
        return PrefetchResult(
            source=source,
            loaded=None,
            error=exc,
            load_seconds=time.perf_counter() - started,
        )


def iter_prefetched_full_cut_items(
    sources: Iterable[Any],
    loader: Callable[[Any], LoadedFullCutItem],
    *,
    loader_workers: int,
    prefetch_items: int,
    stats: PrefetchStats | None = None,
) -> Iterator[PrefetchResult]:
    """Load a bounded number of waveforms ahead while yielding source order.

    Futures are submitted before the first batch is assembled. The queue stays
    full before each result is yielded, so background reads continue while the
    caller is blocked in GPU generation. Ordered yielding keeps Lhotse rank
    shards deterministic even if later files finish loading first.
    """

    loader_workers = int(loader_workers)
    prefetch_items = int(prefetch_items)
    if loader_workers < 0:
        raise ValueError("loader_workers must be non-negative.")
    if loader_workers > 0 and prefetch_items <= 0:
        raise ValueError("prefetch_items must be positive when loader_workers > 0.")
    stats = stats if stats is not None else PrefetchStats()

    if loader_workers == 0:
        for source in sources:
            stats.submitted += 1
            wait_started = time.perf_counter()
            result = _timed_full_cut_load(source, loader)
            stats.loader_wait_seconds += time.perf_counter() - wait_started
            stats.completed += 1
            stats.load_seconds += result.load_seconds
            yield result
        return

    source_iterator = iter(sources)
    pending: deque[Any] = deque()
    with ThreadPoolExecutor(
        max_workers=loader_workers,
        thread_name_prefix="vibevoice-audio-loader",
    ) as executor:

        def submit_one() -> bool:
            try:
                source = next(source_iterator)
            except StopIteration:
                return False
            pending.append(executor.submit(_timed_full_cut_load, source, loader))
            stats.submitted += 1
            return True

        for _ in range(prefetch_items):
            if not submit_one():
                break

        while pending:
            future = pending.popleft()
            wait_started = time.perf_counter()
            result = future.result()
            stats.loader_wait_seconds += time.perf_counter() - wait_started
            stats.completed += 1
            stats.load_seconds += result.load_seconds
            # Refill before yielding so GPU work overlaps with a full queue.
            submit_one()
            yield result


def load_kaldi_full_cut_item(runtime: Runtime, item: WaveItem) -> LoadedFullCutItem:
    waveform = _mono_audio(
        runtime.load_audio_item(
            item.audio_path,
            sampling_rate=runtime.sample_rate,
        ),
        mode="first",
    )
    return LoadedFullCutItem(
        source=item,
        waveform=waveform,
        duration=float(waveform.shape[0]) / runtime.sample_rate,
        identity=item.utterance_id,
    )


def load_lhotse_full_cut_item(
    runtime: Runtime,
    cut: Any,
    *,
    channel_mode: str,
) -> LoadedFullCutItem:
    waveform = _mono_audio(cut.load_audio(), mode=channel_mode)
    source_rate = int(getattr(cut, "sampling_rate", 0) or 0)
    waveform = _resample_audio(
        waveform,
        source_rate=source_rate,
        target_rate=runtime.sample_rate,
    )
    return LoadedFullCutItem(
        source=cut,
        waveform=waveform,
        duration=float(cut.duration),
        identity=str(cut.id),
    )


def max_batch_input_tokens(args: argparse.Namespace) -> int:
    """Resolve the padded batch budget while preserving each mode's defaults."""

    configured = int(getattr(args, "max_batch_input_tokens", 0))
    if configured > 0:
        return configured
    batch_size = (
        int(getattr(args, "chunk_batch_size", 4))
        if inference_mode(args) == CHUNK_INFERENCE
        else 1
    )
    return batch_size * int(args.max_length)


def full_cut_prefetch_items(args: argparse.Namespace) -> int:
    """Resolve automatic prefetch depth from the rank-local packed batch size."""

    loader_workers = int(getattr(args, "loader_workers", 0))
    if loader_workers <= 0:
        return 0
    configured = int(getattr(args, "prefetch_items", 0))
    if configured > 0:
        return configured
    return max(2 * int(getattr(args, "batch_size", 1)), loader_workers)


def packed_batch_input_cost(
    items: Sequence[FullCutInferenceItem | InferenceChunk],
) -> int:
    """Return ``batch_size * max(input_length)`` after decoder padding."""

    if not items:
        return 0
    return len(items) * max(item.input_length for item in items)


def packed_batch_would_overflow(
    items: Sequence[FullCutInferenceItem | InferenceChunk],
    candidate: FullCutInferenceItem | InferenceChunk,
    *,
    batch_size: int,
    token_budget: int,
) -> bool:
    """Whether adding ``candidate`` requires flushing a non-empty batch."""

    if not items:
        return False
    if len(items) >= batch_size:
        return True
    return packed_batch_input_cost([*items, candidate]) > token_budget


def prepare_full_cut_inference_item(
    runtime: Runtime,
    source: Any,
    waveform: Any,
    *,
    duration: float,
    identity: str,
    rendered_text: str,
    args: argparse.Namespace,
) -> FullCutInferenceItem:
    """Measure one request before feature extraction and enforce hard limits."""

    input_length = model_input_length(
        runtime.processor,
        rendered_text,
        int(waveform.shape[0]),
    )
    if input_length >= int(args.max_length):
        raise ValueError("Expanded VibeVoice audio prompt leaves no completion budget; use --inference-mode chunk or raise --max-length")
    token_budget = max_batch_input_tokens(args)
    if input_length > token_budget:
        raise ValueError(
            f"full-cut input {identity!r} has input_length={input_length}, exceeding "
            f"--max-batch-input-tokens={token_budget}; use --inference-mode chunk "
            "or raise the batch budget."
        )
    return FullCutInferenceItem(
        source=source,
        waveform=waveform,
        duration=float(duration),
        input_length=input_length,
        identity=str(identity),
    )


def transcribe_full_cut_batch_with_isolation(
    runtime: Runtime,
    items: Sequence[FullCutInferenceItem],
    *,
    rendered_text: str,
    args: argparse.Namespace,
    raw_outputs: list[tuple[FullCutInferenceItem, str]] | None = None,
) -> list[tuple[list[HypothesisSegment] | None, Exception | None]]:
    """Decode a packed batch and bisect failures so one cut cannot poison it."""

    if not items:
        return []
    LOG.info(
        "full_cut_batch size=%d padded_input_tokens=%d input_lengths=%s ids=%s",
        len(items),
        packed_batch_input_cost(items),
        [item.input_length for item in items],
        [item.identity for item in items],
    )
    batch_started = time.perf_counter()
    batch_raw_outputs: list[str] | None = [] if raw_outputs is not None else None
    try:
        batch_kwargs: dict[str, Any] = {
            "durations": [item.duration for item in items],
            "args": args,
            "rendered_text": rendered_text,
        }
        if batch_raw_outputs is not None:
            batch_kwargs["raw_outputs"] = batch_raw_outputs
        results = transcribe_waveform_batch(
            runtime,
            [item.waveform for item in items],
            **batch_kwargs,
        )
        if len(results) != len(items):
            raise RuntimeError(
                f"Full-cut batch returned {len(results)} results for {len(items)} inputs."
            )
        LOG.info(
            "full_cut_batch_done size=%d padded_input_tokens=%d elapsed=%.3f",
            len(items),
            packed_batch_input_cost(items),
            time.perf_counter() - batch_started,
        )
        if raw_outputs is not None:
            if batch_raw_outputs is None or len(batch_raw_outputs) != len(items):
                raise RuntimeError(
                    "Full-cut batch did not return one raw output per input."
                )
            raw_outputs.extend(zip(items, batch_raw_outputs))
        return [(None, result) if isinstance(result, Exception) else (result, None)
                for result in results]
    except Exception as exc:
        if len(items) == 1:
            raw_text = (
                exc.raw_output
                if isinstance(exc, _BatchItemInferenceError)
                else None
            )
            if raw_outputs is not None and raw_text is not None:
                raw_outputs.append((items[0], raw_text))
            cause = exc.cause if isinstance(exc, _BatchItemInferenceError) else exc
            return [(None, cause)]
        middle = len(items) // 2
        LOG.warning(
            "full-cut batch failed ids=%s elapsed=%.3f; retrying two smaller batches: %s",
            [item.identity for item in items],
            time.perf_counter() - batch_started,
            exc,
        )
        return [
            *transcribe_full_cut_batch_with_isolation(
                runtime,
                items[:middle],
                rendered_text=rendered_text,
                args=args,
                raw_outputs=raw_outputs,
            ),
            *transcribe_full_cut_batch_with_isolation(
                runtime,
                items[middle:],
                rendered_text=rendered_text,
                args=args,
                raw_outputs=raw_outputs,
            ),
        ]


def maximum_fitting_chunk_samples(
    processor: Any,
    rendered_text: str,
    *,
    requested_chunk_samples: int,
    max_length: int,
) -> int:
    """Find the largest chunk while reserving at least one completion token."""

    if requested_chunk_samples <= 0:
        raise ValueError("requested_chunk_samples must be positive.")

    def fits(chunk_samples: int) -> bool:
        return model_input_length(processor, rendered_text, chunk_samples) < max_length

    if not fits(1):
        input_length = model_input_length(processor, rendered_text, 1)
        raise ValueError(
            "Prompt leaves no room for audio: "
            f"input_length={input_length}, max_length={max_length}."
        )
    if fits(requested_chunk_samples):
        return requested_chunk_samples

    low, high, best = 1, requested_chunk_samples - 1, 1
    while low <= high:
        middle = (low + high) // 2
        if fits(middle):
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    return best


def _find_energy_split_point(
    waveform: Any,
    search_start: int,
    search_end: int,
    energy_window_samples: int,
) -> int:
    """Cut at the center of the quietest complete mean-square energy frame."""

    import numpy as np

    region = waveform[search_start:search_end]
    window_count = int(region.shape[-1]) // energy_window_samples
    if window_count == 0:
        return search_end
    frames = region[: window_count * energy_window_samples].reshape(
        window_count, energy_window_samples
    )
    energies = np.mean(np.square(frames.astype(np.float64)), axis=1)
    quietest = int(np.argmin(energies))
    return search_start + quietest * energy_window_samples + energy_window_samples // 2


def split_energy_chunks(
    waveform: Any,
    sample_rate: int,
    max_chunk_samples: int,
    *,
    search_window_s: float = 5.0,
    energy_window_s: float = 0.1,
    min_tail_s: float = 0.0,
) -> list[tuple[int, int]]:
    """Partition mono audio into contiguous spans bounded by max_chunk_samples."""

    total_samples = int(waveform.shape[-1])
    if total_samples <= 0:
        return []
    chunk_samples = max(int(max_chunk_samples), 1)
    if total_samples <= chunk_samples:
        return [(0, total_samples)]

    search_samples = max(int(search_window_s * sample_rate), 0)
    energy_window_samples = max(int(energy_window_s * sample_rate), 1)
    min_tail = int(min_tail_s * sample_rate)
    spans: list[tuple[int, int]] = []
    start = 0
    while start < total_samples:
        if total_samples - start <= chunk_samples:
            spans.append((start, total_samples))
            break
        search_start = max(start + chunk_samples - search_samples, start + 1)
        cut = _find_energy_split_point(
            waveform, search_start, start + chunk_samples, energy_window_samples
        )
        tail = total_samples - cut
        if 0 < tail < min_tail <= chunk_samples:
            cut = max(total_samples - min_tail, start + 1)
        spans.append((start, cut))
        start = cut
    return spans


def _iter_inference_chunk_batches(
    chunks: Sequence[InferenceChunk],
    *,
    batch_size: int,
    token_budget: int,
) -> Iterator[list[InferenceChunk]]:
    """Pack variable-length chunks under size and padded-prompt budgets."""

    pending: list[InferenceChunk] = []
    for chunk in chunks:
        if packed_batch_would_overflow(
            pending, chunk, batch_size=batch_size, token_budget=token_budget
        ):
            yield pending
            pending = []
        pending.append(chunk)
    if pending:
        yield pending


def _transcribe_chunk_batch_with_isolation(
    runtime: Runtime,
    waveform: Any,
    chunks: Sequence[InferenceChunk],
    *,
    rendered_text: str,
    args: argparse.Namespace,
    raw_outputs: list[tuple[InferenceChunk, str]] | None = None,
) -> list[list[HypothesisSegment]]:
    """Decode a batch, bisecting only failed calls to retain chunk error context."""

    audios = [
        waveform[chunk.start_sample : chunk.start_sample + chunk.num_samples]
        for chunk in chunks
    ]
    durations = [chunk.num_samples / runtime.sample_rate for chunk in chunks]
    batch_raw_outputs: list[str] | None = [] if raw_outputs is not None else None
    try:
        batch_kwargs: dict[str, Any] = {
            "durations": durations,
            "args": args,
            "rendered_text": rendered_text,
        }
        if batch_raw_outputs is not None:
            batch_kwargs["raw_outputs"] = batch_raw_outputs
        results = transcribe_waveform_batch(runtime, audios, **batch_kwargs)
        if len(results) != len(chunks):
            raise RuntimeError(
                f"Chunk batch returned {len(results)} results for {len(chunks)} chunks."
            )
        if raw_outputs is not None:
            if batch_raw_outputs is None or len(batch_raw_outputs) != len(chunks):
                raise RuntimeError("Chunk batch did not return one raw output per input.")
            raw_outputs.extend(zip(chunks, batch_raw_outputs))
        for chunk, result in zip(chunks, results):
            if isinstance(result, Exception):
                raise ChunkInferenceError(
                    chunk_index=chunk.index,
                    chunk_start=chunk.start_sample / runtime.sample_rate,
                    chunk_end=(chunk.start_sample + chunk.num_samples) / runtime.sample_rate,
                    cause=result,
                ) from result
        return results
    except _BatchItemInferenceError as exc:
        chunk = chunks[exc.item_index]
        if raw_outputs is not None:
            if (
                exc.batch_raw_outputs is not None
                and len(exc.batch_raw_outputs) == len(chunks)
            ):
                raw_outputs.extend(zip(chunks, exc.batch_raw_outputs))
            elif exc.raw_output is not None:
                raw_outputs.append((chunk, exc.raw_output))
        raise ChunkInferenceError(
            chunk_index=chunk.index,
            chunk_start=chunk.start_sample / runtime.sample_rate,
            chunk_end=(chunk.start_sample + chunk.num_samples) / runtime.sample_rate,
            cause=exc.cause,
        ) from exc
    except ChunkInferenceError:
        raise
    except Exception as exc:
        if len(chunks) == 1:
            chunk = chunks[0]
            raise ChunkInferenceError(
                chunk_index=chunk.index,
                chunk_start=chunk.start_sample / runtime.sample_rate,
                chunk_end=(chunk.start_sample + chunk.num_samples) / runtime.sample_rate,
                cause=exc,
            ) from exc
        middle = len(chunks) // 2
        LOG.warning(
            "chunk batch failed chunks=%s; retrying two smaller batches: %s",
            ",".join(str(chunk.index) for chunk in chunks),
            exc,
        )
        return [
            *_transcribe_chunk_batch_with_isolation(
                runtime,
                waveform,
                chunks[:middle],
                rendered_text=rendered_text,
                args=args,
                raw_outputs=raw_outputs,
            ),
            *_transcribe_chunk_batch_with_isolation(
                runtime,
                waveform,
                chunks[middle:],
                rendered_text=rendered_text,
                args=args,
                raw_outputs=raw_outputs,
            ),
        ]


def transcribe_chunked_waveform(
    runtime: Runtime,
    audio: Any,
    *,
    declared_duration: float,
    args: argparse.Namespace,
    raw_outputs: list[RawModelOutput] | None = None,
) -> list[HypothesisSegment]:
    """Batch independent chunks and map their segments onto the original cut."""

    import numpy as np

    waveform = np.asarray(audio, dtype=np.float32).reshape(-1)
    if not waveform.size:
        raise ValueError("Audio contains no samples.")
    if not math.isfinite(declared_duration) or declared_duration <= 0:
        raise ValueError(
            f"Declared duration must be positive and finite, got {declared_duration!r}."
        )

    target_chunk_samples = max(
        1,
        int(round(args.chunk_duration_seconds * runtime.sample_rate)),
    )
    rendered_text = render_model_input(runtime.processor, runtime.prompt)
    token_budget = max_batch_input_tokens(args)
    offset_samples = 0
    chunk_index = 0
    chunks: list[InferenceChunk] = []
    fitting_cache: dict[int, int] = {}
    use_energy = bool(getattr(args, "energy", False))
    energy_spans: Iterator[tuple[int, int]] | None = None
    while offset_samples < int(waveform.shape[0]):
        remaining_samples = int(waveform.shape[0]) - offset_samples
        requested_samples = min(target_chunk_samples, remaining_samples)
        chunk_samples = requested_samples
        chunk_start = offset_samples / runtime.sample_rate
        try:
            if use_energy and energy_spans is not None:
                _, chunk_end = next(energy_spans)
                chunk_samples = chunk_end - offset_samples
            else:
                chunk_samples = fitting_cache.get(requested_samples, 0)
                if not chunk_samples:
                    chunk_samples = maximum_fitting_chunk_samples(
                        runtime.processor,
                        rendered_text,
                        requested_chunk_samples=requested_samples,
                        max_length=min(args.max_length, token_budget),
                    )
                    fitting_cache[requested_samples] = chunk_samples
                if use_energy:
                    energy_spans = iter(
                        split_energy_chunks(
                            waveform,
                            runtime.sample_rate,
                            chunk_samples,
                            search_window_s=getattr(
                                args, "energy_search_window_seconds", 5.0
                            ),
                            energy_window_s=getattr(
                                args, "energy_window_seconds", 0.1
                            ),
                            min_tail_s=getattr(
                                args, "energy_min_tail_seconds", 0.0
                            ),
                        )
                    )
                    _, chunk_end = next(energy_spans)
                    chunk_samples = chunk_end - offset_samples
            chunks.append(
                InferenceChunk(
                    index=chunk_index,
                    start_sample=offset_samples,
                    num_samples=chunk_samples,
                    input_length=model_input_length(
                        runtime.processor,
                        rendered_text,
                        chunk_samples,
                    ),
                )
            )
        except Exception as exc:
            raise ChunkInferenceError(
                chunk_index=chunk_index,
                chunk_start=chunk_start,
                chunk_end=(offset_samples + chunk_samples) / runtime.sample_rate,
                cause=exc,
            ) from exc

        offset_samples += chunk_samples
        chunk_index += 1

    segments_by_chunk: dict[int, list[HypothesisSegment]] = {}
    captured_raw_outputs: list[tuple[InferenceChunk, str]] = []
    try:
        for batch in _iter_inference_chunk_batches(
            chunks,
            batch_size=getattr(args, "chunk_batch_size", 4),
            token_budget=token_budget,
        ):
            LOG.info(
                "chunk_batch chunks=%s batch_size=%d padded_input_tokens=%d "
                "input_lengths=%s",
                ",".join(str(chunk.index) for chunk in batch),
                len(batch),
                packed_batch_input_cost(batch),
                [chunk.input_length for chunk in batch],
            )
            chunk_kwargs: dict[str, Any] = {
                "rendered_text": rendered_text,
                "args": args,
            }
            if raw_outputs is not None:
                chunk_kwargs["raw_outputs"] = captured_raw_outputs
            local_batches = _transcribe_chunk_batch_with_isolation(
                runtime,
                waveform,
                batch,
                **chunk_kwargs,
            )
            for chunk, local_segments in zip(batch, local_batches):
                segments_by_chunk[chunk.index] = local_segments
                LOG.info(
                    "chunk=%d start=%.3f duration=%.3f segments=%d",
                    chunk.index,
                    chunk.start_sample / runtime.sample_rate,
                    chunk.num_samples / runtime.sample_rate,
                    len(local_segments),
                )
    finally:
        if raw_outputs is not None:
            for chunk, raw_text in sorted(
                captured_raw_outputs,
                key=lambda item: item[0].index,
            ):
                raw_outputs.append(
                    RawModelOutput(
                        chunk_index=chunk.index,
                        num_chunks=len(chunks),
                        start=chunk.start_sample / runtime.sample_rate,
                        duration=chunk.num_samples / runtime.sample_rate,
                        raw_output=raw_text,
                    )
                )

    prepared: list[HypothesisSegment] = []
    for chunk in chunks:
        chunk_start = chunk.start_sample / runtime.sample_rate
        for segment in segments_by_chunk[chunk.index]:
            start = min(declared_duration, max(0.0, chunk_start + segment.start))
            end = min(declared_duration, max(0.0, chunk_start + segment.end))
            if end <= start:
                continue
            prepared.append(
                HypothesisSegment(
                    start=start,
                    end=end,
                    speaker=segment.speaker,
                    text=segment.text,
                    chunk_index=chunk.index,
                )
            )
    return prepared


def transcribe_waveform_by_mode(
    runtime: Runtime,
    audio: Any,
    *,
    declared_duration: float,
    args: argparse.Namespace,
    raw_outputs: list[RawModelOutput] | None = None,
) -> list[HypothesisSegment]:
    """Dispatch one source waveform through full-cut or chunk inference."""

    decode_mode = inference_mode(args)
    if decode_mode == CHUNK_INFERENCE:
        chunk_kwargs: dict[str, Any] = {
            "declared_duration": declared_duration,
            "args": args,
        }
        if raw_outputs is not None:
            chunk_kwargs["raw_outputs"] = raw_outputs
        return transcribe_chunked_waveform(runtime, audio, **chunk_kwargs)
    waveform_kwargs: dict[str, Any] = {
        "duration": declared_duration,
        "args": args,
    }
    if raw_outputs is not None:
        waveform_kwargs["raw_outputs"] = raw_outputs
    return transcribe_waveform(runtime, audio, **waveform_kwargs)


def _stm_line(utterance_id: str, segment: HypothesisSegment) -> str:
    """Return the six fields required by MeetEval's STM reader."""
    speaker = "_".join(segment.speaker.split()) or "S00"
    transcript = " ".join(segment.text.split())
    return (
        f"{utterance_id} 1 {speaker} {segment.start:.3f} {segment.end:.3f} {transcript}\n"
    )


def write_error_shard(path: Path, errors: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as output:
            for error in errors:
                output.write(json.dumps(error, ensure_ascii=False) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def open_kaldi_result_writer(path: Path) -> Iterator[Callable]:
    """Write hypotheses in the requested format without rounding cut timestamps."""
    if output_mode(path) == "lhotse":
        CutSet, SupervisionSegment, fastcopy = _require_lhotse()
        from lhotse import MonoCut, Recording

        with CutSet.open_writer(path, overwrite=True) as writer:
            def write(item: WaveItem, segments: Sequence[HypothesisSegment]) -> None:
                recording = Recording.from_file(item.audio_path, recording_id=item.utterance_id)
                cut = MonoCut(
                    id=item.utterance_id,
                    start=0.0,
                    duration=recording.duration,
                    channel=recording.channel_ids[0],
                    recording=recording,
                )
                writer.write(fastcopy(cut, supervisions=build_lhotse_supervisions(cut, segments, SupervisionSegment)))
            yield write
    else:
        with path.open("w", encoding="utf-8") as output:
            def write(item: WaveItem, segments: Sequence[HypothesisSegment]) -> None:
                for segment in segments:
                    output.write(_stm_line(item.utterance_id, segment))
            yield write


def _run_kaldi_full_cut_worker(
    args: argparse.Namespace,
    context: DistributedContext,
    runtime: Runtime,
    shard_path: Path,
    raw_output: Any = None,
) -> tuple[int, int]:
    """Pack independent Kaldi recordings into bounded full-cut model calls."""

    source = source_path(args)
    processed = 0
    errors: list[dict[str, Any]] = []
    pending: list[FullCutInferenceItem] = []
    rendered_text = render_model_input(runtime.processor, runtime.prompt)
    token_budget = max_batch_input_tokens(args)
    batch_size = int(args.batch_size)
    loader_workers = int(getattr(args, "loader_workers", 0))
    prefetch_items = full_cut_prefetch_items(args)
    prefetch_stats = PrefetchStats()
    pipeline_started = time.perf_counter()
    shard_path.parent.mkdir(parents=True, exist_ok=True)

    with open_kaldi_result_writer(shard_path) as write_result:

        def record_error(item: WaveItem, exc: Exception) -> None:
            LOG.error(
                "rank=%d failed utterance_id=%s: %s",
                context.rank,
                item.utterance_id,
                exc,
            )
            errors.append(
                {
                    "input_type": "kaldi",
                    "utterance_id": item.utterance_id,
                    "audio_path": item.audio_path,
                    "error": str(exc),
                }
            )

        def flush() -> None:
            nonlocal pending, processed
            if not pending:
                return
            captured_raw_outputs: list[tuple[FullCutInferenceItem, str]] = []
            results = transcribe_full_cut_batch_with_isolation(
                runtime,
                pending,
                rendered_text=rendered_text,
                args=args,
                raw_outputs=captured_raw_outputs if raw_output is not None else None,
            )
            if len(results) != len(pending):
                raise RuntimeError(
                    f"Packed full-cut decode returned {len(results)} rows for "
                    f"{len(pending)} Kaldi recordings."
                )
            for prepared, (segments, error) in zip(pending, results):
                wave_item = prepared.source
                if error is not None or segments is None:
                    record_error(
                        wave_item,
                        error or RuntimeError("full-cut batch returned no result"),
                    )
                    continue
                try:
                    write_result(wave_item, segments)
                except Exception as exc:
                    record_error(wave_item, exc)
                    continue
                processed += 1
            for prepared, raw_text in captured_raw_outputs:
                write_raw_model_outputs(
                    raw_output,
                    source_id=prepared.identity,
                    raw_outputs=[
                        RawModelOutput(
                            chunk_index=0,
                            num_chunks=1,
                            start=0.0,
                            duration=prepared.duration,
                            raw_output=raw_text,
                        )
                    ],
                )
            pending = []

        rank_items = (
            item
            for item in iter_wave_items(source, wav_scp=bool(args.wav_scp))
            if item.index % context.world_size == context.rank
        )
        loaded_items = iter_prefetched_full_cut_items(
            rank_items,
            lambda item: load_kaldi_full_cut_item(runtime, item),
            loader_workers=loader_workers,
            prefetch_items=prefetch_items,
            stats=prefetch_stats,
        )
        for load_result in loaded_items:
            item = load_result.source
            if load_result.error is not None or load_result.loaded is None:
                record_error(
                    item,
                    load_result.error or RuntimeError("audio loader returned no waveform"),
                )
                continue
            loaded = load_result.loaded
            try:
                prepared = prepare_full_cut_inference_item(
                    runtime,
                    item,
                    loaded.waveform,
                    duration=loaded.duration,
                    identity=loaded.identity,
                    rendered_text=rendered_text,
                    args=args,
                )
            except Exception as exc:  # Keep other recordings running.
                LOG.exception(
                    "rank=%d failed measuring utterance_id=%s",
                    context.rank,
                    item.utterance_id,
                )
                record_error(item, exc)
                continue
            if packed_batch_would_overflow(
                pending,
                prepared,
                batch_size=batch_size,
                token_budget=token_budget,
            ):
                flush()
            pending.append(prepared)
        flush()

    pipeline_elapsed = time.perf_counter() - pipeline_started
    LOG.info(
        "full_cut_pipeline rank=%d input_mode=kaldi loader_workers=%d "
        "prefetch_items=%d loaded=%d load_seconds=%.3f loader_wait_seconds=%.3f "
        "loader_wait_ratio=%.1f%% elapsed=%.3f",
        context.rank,
        loader_workers,
        prefetch_items,
        prefetch_stats.completed,
        prefetch_stats.load_seconds,
        prefetch_stats.loader_wait_seconds,
        100.0 * prefetch_stats.loader_wait_seconds / max(pipeline_elapsed, 1e-9),
        pipeline_elapsed,
    )
    write_error_shard(error_shard_path(resolve_output_path(args), context), errors)
    return processed, len(errors)


def _run_kaldi_chunk_worker(
    args: argparse.Namespace,
    context: DistributedContext,
    runtime: Runtime,
    shard_path: Path,
    raw_output: Any = None,
) -> tuple[int, int]:
    source = source_path(args)
    processed = 0
    errors: list[dict[str, Any]] = []
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    with open_kaldi_result_writer(shard_path) as write_result:
        for item in iter_wave_items(source, wav_scp=bool(args.wav_scp)):
            if item.index % context.world_size != context.rank:
                continue
            captured_raw_outputs: list[RawModelOutput] = []
            try:
                waveform = _mono_audio(
                    runtime.load_audio_item(item.audio_path, sampling_rate=runtime.sample_rate),
                    mode="first",
                )
                duration = float(waveform.shape[0]) / runtime.sample_rate
                segments = transcribe_waveform_by_mode(
                    runtime,
                    waveform,
                    declared_duration=duration,
                    args=args,
                    raw_outputs=(
                        captured_raw_outputs if raw_output is not None else None
                    ),
                )
                write_result(item, segments)
                processed += 1
            except Exception as exc:  # Keep other recordings running on malformed inputs.
                LOG.exception("rank=%d failed utterance_id=%s", context.rank, item.utterance_id)
                errors.append(
                    {
                        "input_type": "kaldi",
                        "utterance_id": item.utterance_id,
                        "audio_path": item.audio_path,
                        "error": str(exc),
                    }
                )
            write_raw_model_outputs(
                raw_output,
                source_id=item.utterance_id,
                raw_outputs=captured_raw_outputs,
            )
    write_error_shard(error_shard_path(resolve_output_path(args), context), errors)
    return processed, len(errors)


def run_kaldi_worker(
    args: argparse.Namespace,
    context: DistributedContext,
    runtime: Runtime,
    shard_path: Path,
    raw_shard_path: Path | None = None,
) -> tuple[int, int]:
    with open_raw_output_shard(raw_shard_path) as raw_output:
        if inference_mode(args) == FULL_CUT_INFERENCE:
            return _run_kaldi_full_cut_worker(
                args,
                context,
                runtime,
                shard_path,
                raw_output=raw_output,
            )
        return _run_kaldi_chunk_worker(
            args,
            context,
            runtime,
            shard_path,
            raw_output=raw_output,
        )


def _require_lhotse() -> tuple[Any, Any, Any]:
    try:
        from lhotse import CutSet, SupervisionSegment
        from lhotse.utils import fastcopy
    except ImportError as exc:
        raise ImportError(
            "Lhotse input/output requires the optional 'lhotse' package. Install it in the inference environment."
        ) from exc
    return CutSet, SupervisionSegment, fastcopy


def _recording_id(cut: Any) -> str:
    recording_id = getattr(cut, "recording_id", None)
    if recording_id:
        return str(recording_id)
    recording = getattr(cut, "recording", None)
    if recording is not None and getattr(recording, "id", None):
        return str(recording.id)
    raise ValueError(f"Cut {getattr(cut, 'id', '<unknown>')!r} has no recording ID.")


def build_lhotse_supervisions(
    cut: Any,
    segments: Sequence[HypothesisSegment],
    supervision_cls: Any,
) -> list[Any]:
    recording_id = _recording_id(cut)
    channel = getattr(cut, "channel", 0)
    if channel is None:
        channel = 0
    supervisions = []
    for index, segment in enumerate(segments):
        identifier = f"{cut.id}-hyp-{index:04d}"
        if segment.chunk_index is not None:
            identifier += f"-chunk{segment.chunk_index}"
        supervisions.append(
            supervision_cls(
                id=identifier,
                recording_id=recording_id,
                start=segment.start,
                duration=segment.end - segment.start,
                channel=channel,
                text=segment.text,
                speaker=segment.speaker,
            )
        )
    return supervisions


def _chunk_error_details(exc: Exception) -> dict[str, Any]:
    if not isinstance(exc, ChunkInferenceError):
        return {}
    return {
        "chunk_index": exc.chunk_index,
        "chunk_start": exc.chunk_start,
        "chunk_end": exc.chunk_end,
    }


def _run_lhotse_full_cut_worker(
    args: argparse.Namespace,
    context: DistributedContext,
    runtime: Runtime,
    shard_path: Path,
    raw_output: Any = None,
) -> tuple[int, int]:
    """Pack rank-local Lhotse cuts while retaining source order in the shard."""

    CutSet, SupervisionSegment, fastcopy = _require_lhotse()
    processed = 0
    errors: list[dict[str, Any]] = []
    pending: list[FullCutInferenceItem] = []
    source = source_path(args)
    rendered_text = render_model_input(runtime.processor, runtime.prompt)
    token_budget = max_batch_input_tokens(args)
    batch_size = int(args.batch_size)
    loader_workers = int(getattr(args, "loader_workers", 0))
    prefetch_items = full_cut_prefetch_items(args)
    prefetch_stats = PrefetchStats()
    pipeline_started = time.perf_counter()
    shard_path.parent.mkdir(parents=True, exist_ok=True)

    with CutSet.open_writer(shard_path, overwrite=True) as writer:

        def record_error(cut: Any, exc: Exception) -> None:
            LOG.error(
                "rank=%d failed cut_id=%s: %s",
                context.rank,
                getattr(cut, "id", "<unknown>"),
                exc,
            )
            errors.append(
                {
                    "input_type": "lhotse",
                    "cut_id": str(getattr(cut, "id", "<unknown>")),
                    "error": str(exc),
                    **_chunk_error_details(exc),
                }
            )

        def flush() -> None:
            nonlocal pending, processed
            if not pending:
                return
            captured_raw_outputs: list[tuple[FullCutInferenceItem, str]] = []
            results = transcribe_full_cut_batch_with_isolation(
                runtime,
                pending,
                rendered_text=rendered_text,
                args=args,
                raw_outputs=captured_raw_outputs if raw_output is not None else None,
            )
            if len(results) != len(pending):
                raise RuntimeError(
                    f"Packed full-cut decode returned {len(results)} rows for "
                    f"{len(pending)} Lhotse cuts."
                )
            for prepared, (segments, error) in zip(pending, results):
                cut = prepared.source
                if error is not None or segments is None:
                    record_error(
                        cut,
                        error or RuntimeError("full-cut batch returned no result"),
                    )
                    supervisions = []
                else:
                    supervisions = build_lhotse_supervisions(
                        cut,
                        segments,
                        SupervisionSegment,
                    )
                    processed += 1
                writer.write(fastcopy(cut, supervisions=supervisions))
            for prepared, raw_text in captured_raw_outputs:
                write_raw_model_outputs(
                    raw_output,
                    source_id=prepared.identity,
                    raw_outputs=[
                        RawModelOutput(
                            chunk_index=0,
                            num_chunks=1,
                            start=0.0,
                            duration=prepared.duration,
                            raw_output=raw_text,
                        )
                    ],
                )
            pending = []

        rank_cuts = (
            cut
            for index, cut in enumerate(CutSet.from_jsonl_lazy(source))
            if index % context.world_size == context.rank
        )
        loaded_cuts = iter_prefetched_full_cut_items(
            rank_cuts,
            lambda cut: load_lhotse_full_cut_item(
                runtime,
                cut,
                channel_mode=args.lhotse_channel_mode,
            ),
            loader_workers=loader_workers,
            prefetch_items=prefetch_items,
            stats=prefetch_stats,
        )
        for load_result in loaded_cuts:
            cut = load_result.source
            if load_result.error is not None or load_result.loaded is None:
                # Pending cuts precede this one in the rank-local shard.
                flush()
                record_error(
                    cut,
                    load_result.error or RuntimeError("audio loader returned no waveform"),
                )
                writer.write(fastcopy(cut, supervisions=[]))
                continue
            loaded = load_result.loaded
            try:
                prepared = prepare_full_cut_inference_item(
                    runtime,
                    cut,
                    loaded.waveform,
                    duration=loaded.duration,
                    identity=loaded.identity,
                    rendered_text=rendered_text,
                    args=args,
                )
            except Exception as exc:  # Preserve failed cuts with empty hypotheses.
                LOG.exception(
                    "rank=%d failed preparing cut_id=%s",
                    context.rank,
                    getattr(cut, "id", "<unknown>"),
                )
                # Pending cuts precede this one in the rank-local shard.
                flush()
                record_error(cut, exc)
                writer.write(fastcopy(cut, supervisions=[]))
                continue
            if packed_batch_would_overflow(
                pending,
                prepared,
                batch_size=batch_size,
                token_budget=token_budget,
            ):
                flush()
            pending.append(prepared)
        flush()

    pipeline_elapsed = time.perf_counter() - pipeline_started
    LOG.info(
        "full_cut_pipeline rank=%d input_mode=lhotse loader_workers=%d "
        "prefetch_items=%d loaded=%d load_seconds=%.3f loader_wait_seconds=%.3f "
        "loader_wait_ratio=%.1f%% elapsed=%.3f",
        context.rank,
        loader_workers,
        prefetch_items,
        prefetch_stats.completed,
        prefetch_stats.load_seconds,
        prefetch_stats.loader_wait_seconds,
        100.0 * prefetch_stats.loader_wait_seconds / max(pipeline_elapsed, 1e-9),
        pipeline_elapsed,
    )
    write_error_shard(error_shard_path(resolve_output_path(args), context), errors)
    return processed, len(errors)


def _run_lhotse_chunk_worker(
    args: argparse.Namespace,
    context: DistributedContext,
    runtime: Runtime,
    shard_path: Path,
    raw_output: Any = None,
) -> tuple[int, int]:
    CutSet, SupervisionSegment, fastcopy = _require_lhotse()
    processed = 0
    errors: list[dict[str, Any]] = []
    source = source_path(args)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    with CutSet.open_writer(shard_path, overwrite=True) as writer:
        for index, cut in enumerate(CutSet.from_jsonl_lazy(source)):
            if index % context.world_size != context.rank:
                continue
            captured_raw_outputs: list[RawModelOutput] = []
            try:
                waveform = _mono_audio(cut.load_audio(), mode=args.lhotse_channel_mode)
                source_rate = int(getattr(cut, "sampling_rate", 0) or 0)
                waveform = _resample_audio(
                    waveform,
                    source_rate=source_rate,
                    target_rate=runtime.sample_rate,
                )
                segments = transcribe_waveform_by_mode(
                    runtime,
                    waveform,
                    declared_duration=float(cut.duration),
                    args=args,
                    raw_outputs=(
                        captured_raw_outputs if raw_output is not None else None
                    ),
                )
                supervisions = build_lhotse_supervisions(cut, segments, SupervisionSegment)
                processed += 1
            except Exception as exc:  # Preserve the cut but replace its references with an empty hypothesis.
                LOG.exception("rank=%d failed cut_id=%s", context.rank, getattr(cut, "id", "<unknown>"))
                supervisions = []
                errors.append(
                    {
                        "input_type": "lhotse",
                        "cut_id": str(getattr(cut, "id", "<unknown>")),
                        "error": str(exc),
                        **_chunk_error_details(exc),
                    }
                )
            write_raw_model_outputs(
                raw_output,
                source_id=str(getattr(cut, "id", "<unknown>")),
                raw_outputs=captured_raw_outputs,
            )
            writer.write(fastcopy(cut, supervisions=supervisions))
    write_error_shard(error_shard_path(resolve_output_path(args), context), errors)
    return processed, len(errors)


def run_lhotse_worker(
    args: argparse.Namespace,
    context: DistributedContext,
    runtime: Runtime,
    shard_path: Path,
    raw_shard_path: Path | None = None,
) -> tuple[int, int]:
    with open_raw_output_shard(raw_shard_path) as raw_output:
        if inference_mode(args) == FULL_CUT_INFERENCE:
            return _run_lhotse_full_cut_worker(
                args,
                context,
                runtime,
                shard_path,
                raw_output=raw_output,
            )
        return _run_lhotse_chunk_worker(
            args,
            context,
            runtime,
            shard_path,
            raw_output=raw_output,
        )


def wait_for_files(paths: Iterable[Path], *, timeout_seconds: float) -> None:
    paths = list(paths)
    started = time.monotonic()
    next_log = started
    while True:
        missing = [path for path in paths if not path.is_file()]
        if not missing:
            return
        now = time.monotonic()
        elapsed = now - started
        if elapsed >= timeout_seconds:
            raise TimeoutError("Timed out waiting for rank-local files: " + ", ".join(map(str, missing)))
        if now >= next_log:
            LOG.info(
                "waiting for rank-local files ready=%d/%d elapsed=%.1fs",
                len(paths) - len(missing),
                len(paths),
                elapsed,
            )
            next_log = now + 30.0
        time.sleep(min(1.0, max(0.0, timeout_seconds - elapsed)))


def merge_kaldi_shards(output_path: Path, shard_paths: Sequence[Path]) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_output_path(output_path)
    if output_mode(output_path) == "lhotse":
        CutSet, _, _ = _require_lhotse()
        count = 0
        try:
            with CutSet.open_writer(temporary, overwrite=True) as writer:
                for shard_path in shard_paths:
                    for cut in CutSet.from_jsonl_lazy(shard_path):
                        writer.write(cut)
                        count += 1
            os.replace(temporary, output_path)
        finally:
            temporary.unlink(missing_ok=True)
        return count
    try:
        with temporary.open("w", encoding="utf-8") as output:
            for shard_path in shard_paths:
                with shard_path.open("r", encoding="utf-8") as shard:
                    shutil.copyfileobj(shard, output)
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return sum(1 for _ in output_path.open("r", encoding="utf-8"))


def merge_raw_output_shards(
    output_path: Path,
    shard_paths: Sequence[Path],
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
    records = 0
    try:
        with temporary.open("w", encoding="utf-8") as output:
            for shard_path in shard_paths:
                with shard_path.open("r", encoding="utf-8") as shard:
                    for line in shard:
                        output.write(line)
                        if line.strip():
                            records += 1
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return records


@contextmanager
def open_merged_cut_writer(path: Path) -> Iterator[Any]:
    if output_mode(path) == "lhotse":
        CutSet, _, _ = _require_lhotse()
        with CutSet.open_writer(path, overwrite=True) as writer:
            yield writer
    else:
        with path.open("w", encoding="utf-8") as output:
            class StmWriter:
                def write(self, cut: Any) -> None:
                    for supervision in cut.supervisions:
                        output.write(_stm_line(str(cut.id), HypothesisSegment(
                            start=supervision.start,
                            end=supervision.start + supervision.duration,
                            speaker=supervision.speaker or "S00",
                            text=supervision.text or "",
                        )))
            yield StmWriter()


def merge_lhotse_shards(
    args: argparse.Namespace,
    context: DistributedContext,
    output_path: Path,
    shard_paths: Sequence[Path],
) -> int:
    CutSet, _, fastcopy = _require_lhotse()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_output_path(output_path)
    shard_iterators = [iter(CutSet.from_jsonl_lazy(path)) for path in shard_paths]
    cut_count = 0
    try:
        with open_merged_cut_writer(temporary) as writer:
            for index, source_cut in enumerate(CutSet.from_jsonl_lazy(source_path(args))):
                shard_cut = next(shard_iterators[index % context.world_size], None)
                if shard_cut is None:
                    raise RuntimeError(
                        f"Shard {shard_paths[index % context.world_size]} ended before cut {source_cut.id!r}."
                    )
                if str(shard_cut.id) != str(source_cut.id):
                    raise RuntimeError(
                        f"Shard ordering mismatch: expected cut {source_cut.id!r}, got {shard_cut.id!r}."
                    )
                writer.write(fastcopy(source_cut, supervisions=shard_cut.supervisions))
                cut_count += 1
            for shard_path, iterator in zip(shard_paths, shard_iterators):
                if next(iterator, None) is not None:
                    raise RuntimeError(f"Shard {shard_path} contains more cuts than the input manifest.")
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return cut_count


def write_rttm_output(output_path: Path, mode: str) -> Path:
    """Export merged hypotheses, using recording-relative times for Lhotse."""
    destination = rttm_output_path(output_path)
    temporary = temporary_output_path(destination)

    def rows() -> Iterator[tuple[str, Any, float, float, str]]:
        if mode == "kaldi":
            with output_path.open("r", encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    recording, channel, speaker, start, end, *_ = line.split(maxsplit=5)
                    yield recording, channel, float(start), float(end) - float(start), speaker
        else:
            CutSet, _, _ = _require_lhotse()
            for cut in CutSet.from_jsonl_lazy(output_path):
                for supervision in cut.supervisions:
                    channels = supervision.channel
                    if not isinstance(channels, list):
                        channels = [channels]
                    for channel in channels:
                        yield (
                            supervision.recording_id,
                            channel,
                            cut.start + supervision.start,
                            supervision.duration,
                            supervision.speaker or "S00",
                        )

    try:
        with temporary.open("w", encoding="utf-8") as output:
            for recording, channel, start, duration, speaker in rows():
                speaker = "_".join(speaker.split()) or "S00"
                output.write(
                    f"SPEAKER {recording} {channel} {start:.3f} {duration:.3f} "
                    f"<NA> <NA> {speaker} <NA> <NA>\n"
                )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def count_error_records(paths: Iterable[Path]) -> int:
    count = 0
    for path in paths:
        with path.open("r", encoding="utf-8") as source:
            count += sum(1 for line in source if line.strip())
    return count


def run(args: argparse.Namespace, context: DistributedContext) -> None:
    validate_args(args)
    mode = input_mode(args)
    decode_mode = inference_mode(args)
    input_path = source_path(args)
    output_path = resolve_output_path(args)
    save_raw_output = bool(getattr(args, "save_raw_output", False))
    final_raw_output_path = raw_output_path(output_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input does not exist: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("The final output path must differ from the input path.")
    if save_raw_output and final_raw_output_path.resolve() in {
        input_path.resolve(),
        output_path.resolve(),
    }:
        raise ValueError(
            "raw.jsonl must differ from both the input source and final output path."
        )
    if output_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {output_path}. Pass --overwrite to replace it.")
    if getattr(args, "rttm", False):
        final_rttm_path = rttm_output_path(output_path)
        if final_rttm_path.resolve() in {input_path.resolve(), output_path.resolve()}:
            raise ValueError("The RTTM output path must differ from the input and final output paths.")
        if final_rttm_path.exists() and not args.overwrite:
            raise FileExistsError(f"RTTM output already exists: {final_rttm_path}. Pass --overwrite to replace it.")
    if save_raw_output and final_raw_output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Raw output already exists: {final_raw_output_path}. "
            "Pass --overwrite to replace it."
        )

    shard_path = result_shard_path(output_path, context, mode)
    rank_error_path = error_shard_path(output_path, context)
    rank_raw_output_path = (
        raw_output_shard_path(output_path, context) if save_raw_output else None
    )
    shard_path.unlink(missing_ok=True)
    rank_error_path.unlink(missing_ok=True)
    if rank_raw_output_path is not None:
        rank_raw_output_path.unlink(missing_ok=True)

    LOG.info(
        "starting rank=%d/%d input_mode=%s inference_mode=%s batch_size=%s "
        "max_batch_input_tokens=%s max_length=%d chunk_batch_size=%s energy=%s "
        "loader_workers=%s prefetch_items=%s save_raw_output=%s",
        context.rank,
        context.world_size,
        mode,
        decode_mode,
        args.batch_size if decode_mode == FULL_CUT_INFERENCE else "n/a",
        max_batch_input_tokens(args),
        args.max_length,
        args.chunk_batch_size if decode_mode == CHUNK_INFERENCE else "n/a",
        bool(getattr(args, "energy", False)) if decode_mode == CHUNK_INFERENCE else "n/a",
        args.loader_workers if decode_mode == FULL_CUT_INFERENCE else "n/a",
        full_cut_prefetch_items(args) if decode_mode == FULL_CUT_INFERENCE else "n/a",
        save_raw_output,
    )
    if mode == "lhotse" or output_mode(output_path) == "lhotse":
        _require_lhotse()
    runtime = load_runtime(args, context)
    try:
        if mode == "kaldi":
            processed, errors = run_kaldi_worker(
                args,
                context,
                runtime,
                shard_path,
                raw_shard_path=rank_raw_output_path,
            )
        else:
            processed, errors = run_lhotse_worker(
                args,
                context,
                runtime,
                shard_path,
                raw_shard_path=rank_raw_output_path,
            )
        LOG.info(
            "rank=%d completed input_mode=%s inference_mode=%s processed=%d errors=%d shard=%s",
            context.rank,
            mode,
            decode_mode,
            processed,
            errors,
            shard_path,
        )
    finally:
        del runtime
        gc.collect()

    if context.rank != 0:
        return

    shard_paths = [
        result_shard_path(output_path, DistributedContext(rank=rank, world_size=context.world_size), mode)
        for rank in range(context.world_size)
    ]
    error_paths = [
        error_shard_path(output_path, DistributedContext(rank=rank, world_size=context.world_size))
        for rank in range(context.world_size)
    ]
    raw_output_paths = (
        [
            raw_output_shard_path(
                output_path,
                DistributedContext(rank=rank, world_size=context.world_size),
            )
            for rank in range(context.world_size)
        ]
        if save_raw_output
        else []
    )
    wait_for_files(
        [*shard_paths, *error_paths, *raw_output_paths],
        timeout_seconds=args.shard_wait_timeout_seconds,
    )
    if mode == "kaldi":
        final_records = merge_kaldi_shards(output_path, shard_paths)
        summary_name = "cuts" if output_mode(output_path) == "lhotse" else "stm_segments"
    else:
        final_records = merge_lhotse_shards(args, context, output_path, shard_paths)
        summary_name = "cuts" if output_mode(output_path) == "lhotse" else "stm_segments"
    if getattr(args, "rttm", False):
        LOG.info("wrote RTTM output=%s", write_rttm_output(output_path, output_mode(output_path)))
    raw_records = (
        merge_raw_output_shards(final_raw_output_path, raw_output_paths)
        if save_raw_output
        else 0
    )
    total_errors = count_error_records(error_paths)
    LOG.info(
        "wrote final output=%s %s=%d errors=%d raw_output=%s raw_records=%d "
        "rank_shards=%s",
        output_path,
        summary_name,
        final_records,
        total_errors,
        final_raw_output_path if save_raw_output else "disabled",
        raw_records,
        ", ".join(str(path) for path in shard_paths),
    )
