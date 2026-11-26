#!/usr/bin/env python3
"""Data-parallel MOSS benchmark inference for Kaldi and Lhotse inputs.

Launch one process per GPU with ``torchrun``.  Every process loads one complete
model replica, handles a deterministic round-robin share of the input, and
writes a rank-local result.  Rank 0 waits for all local files and streams them
into the requested final output.

``full-cut`` mode sends every source cut/recording to the model once and packs
short inputs along the batch dimension under a padded-token budget. ``chunk``
mode decodes independent windows without a speaker cache and maps their
hypotheses back onto the original timeline. ``--energy`` moves chunk boundaries
to low-energy regions within the requested duration and model input limit.
Both modes keep a one-input-cut-to-one-output-cut manifest shape when writing
Lhotse cuts.

The output suffix selects the format independently of input: .jsonl/.jsonl.gz
writes Lhotse cuts; other suffixes write STM. Kaldi cuts span the complete
source recording, with duration obtained from Recording.from_file().

Select ``--backend vllm`` for native MOSS inference (vLLM >= 0.26), using
an original HF model or a complete GSPO HF export; LoRA adapters are rejected.
``full`` is an alias for ``full-cut`` for either backend.

The script deliberately has no third-party imports at module import time.  This
makes ``--help`` and its input/output helpers available before the runtime
dependencies are installed; model and Lhotse imports are requested only by the
selected input mode.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import shutil
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence


SCRIPT_ROOT = Path(__file__).resolve().parent
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from infer_utils.moss_generation import moss_generation_config


LOG = logging.getLogger("mtd_data_parallel_infer")
FULL_CUT_INFERENCE = "full-cut"
CHUNK_INFERENCE = "chunk"
INFERENCE_MODES = (FULL_CUT_INFERENCE, CHUNK_INFERENCE, "full")


@dataclass(frozen=True)
class DistributedContext:
    rank: int = 0
    world_size: int = 1
    local_rank: int = 0

    @property
    def enabled(self) -> bool:
        return self.world_size > 1


@dataclass(frozen=True)
class WaveItem:
    index: int
    utterance_id: str
    audio_path: str


@dataclass(frozen=True)
class HypothesisSegment:
    start: float
    end: float
    speaker: str
    text: str
    chunk_index: int | None = None


@dataclass(frozen=True)
class RawModelOutput:
    """Unparsed text emitted for one full-cut or chunk model request."""

    chunk_index: int
    num_chunks: int
    start: float
    duration: float
    raw_output: str


@dataclass(frozen=True)
class InferenceChunk:
    index: int
    start_sample: int
    num_samples: int
    input_length: int


@dataclass(frozen=True)
class FullCutInferenceItem:
    """One prepared full-cut request waiting for a packed model call."""

    source: Any
    waveform: Any
    duration: float
    input_length: int
    identity: str


@dataclass(frozen=True)
class LoadedFullCutItem:
    """One waveform loaded by the CPU/I/O stage of the full-cut pipeline."""

    source: Any
    waveform: Any
    duration: float
    identity: str


@dataclass(frozen=True)
class PrefetchResult:
    """Keep source context and timing even when one background load fails."""

    source: Any
    loaded: LoadedFullCutItem | None
    error: Exception | None
    load_seconds: float


@dataclass
class PrefetchStats:
    submitted: int = 0
    completed: int = 0
    load_seconds: float = 0.0
    loader_wait_seconds: float = 0.0


class ChunkInferenceError(RuntimeError):
    """Attach cut-local chunk context to a failed chunk inference."""

    def __init__(
        self,
        *,
        chunk_index: int,
        chunk_start: float,
        chunk_end: float,
        cause: Exception,
    ) -> None:
        self.chunk_index = int(chunk_index)
        self.chunk_start = float(chunk_start)
        self.chunk_end = float(chunk_end)
        super().__init__(
            f"chunk {self.chunk_index} [{self.chunk_start:.3f}, "
            f"{self.chunk_end:.3f}] failed: {cause}"
        )


class _BatchItemInferenceError(RuntimeError):
    """Identify a post-generation failure for one row of a chunk batch."""

    def __init__(
        self,
        item_index: int,
        cause: Exception,
        *,
        raw_output: str | None = None,
        batch_raw_outputs: Sequence[str] | None = None,
    ) -> None:
        self.item_index = int(item_index)
        self.cause = cause
        self.raw_output = raw_output
        self.batch_raw_outputs = (
            list(batch_raw_outputs) if batch_raw_outputs is not None else None
        )
        super().__init__(f"batch item {self.item_index} failed: {cause}")


@dataclass
class Runtime:
    model: Any
    processor: Any
    device: Any
    dtype: Any
    prompt: str
    sample_rate: int
    generate_transcription: Any
    load_audio_item: Any
    parse_transcript: Any
    adaptive_tokens_handle: Any = None
    backend: str = "transformers"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-GPU data-parallel MOSS-Transcribe-Diarize inference.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local model directory.")
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--vllm-tensor-parallel-size", type=int, default=1)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--vllm-enforce-eager", action="store_true")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wav-scp", help="Kaldi wav.scp: one '<utt-id> <local-audio-path>' row per recording.")
    source.add_argument(
        "--wav-list",
        help="One local audio path per row, or '<utt-id> <local-audio-path>' rows.",
    )
    source.add_argument("--cuts", help="Lhotse cuts.jsonl or cuts.jsonl.gz input manifest.")
    parser.set_defaults(ms_swift_jsonl=None, num_candidates=1, resume=False)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="", help="Final output path: .jsonl/.jsonl.gz writes Lhotse cuts; other suffixes write STM, regardless of input type.")
    parser.add_argument("--rttm", action="store_true", help="Also write a same-stem .rttm beside the final output (Kaldi/Lhotse only).")
    parser.add_argument(
        "--inference-mode",
        choices=INFERENCE_MODES,
        default=FULL_CUT_INFERENCE,
        help=(
            "full-cut sends each complete source cut/recording once; chunk "
            "decodes independent contiguous windows and restores their timestamps."
        ),
    )
    parser.add_argument("--prompt", default="", help="Overrides the repository's default transcription prompt.")
    parser.add_argument("--device", default="auto", help="Single-process device. torchrun always maps rank to cuda:LOCAL_RANK.")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--max-length", type=int, default=131072)
    parser.add_argument(
        "--max-batch-input-tokens",
        type=int,
        default=0,
        help=(
            "Maximum padded prompt tokens per Kaldi/Lhotse generate() call: "
            "batch_size * longest_input_tokens. 0 uses --max-length in full-cut "
            "mode and --chunk-batch-size * --max-length in chunk mode."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Maximum Kaldi/Lhotse full-cut requests per GPU call.",
    )
    parser.add_argument(
        "--loader-workers",
        type=int,
        default=2,
        help=(
            "Background audio read/mono/resample workers per GPU rank in full-cut "
            "mode. 0 disables threaded prefetch."
        ),
    )
    parser.add_argument(
        "--prefetch-items",
        type=int,
        default=0,
        help=(
            "Maximum full-cut audio items submitted ahead per GPU rank. Loaded "
            "waveforms occupy host memory until consumed. 0 automatically uses "
            "max(2 * batch_size, loader_workers)."
        ),
    )
    parser.add_argument(
        "--max-new-token",
        "--max-new-tokens",
        dest="max_new_tokens",
        type=int,
        default=2048,
        help=(
            "Hard ceiling for newly generated tokens per cut. The actual limit is "
            "min(this value, input sequence length + --max-new-token-offset)."
        ),
    )
    parser.add_argument(
        "--max-new-token-offset",
        type=int,
        default=200,
        help="Tokens added to each cut's input length when deriving its output limit.",
    )
    parser.add_argument("--decoding", choices=["greedy", "sample"], default="greedy")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--chunk-duration-seconds",
        type=float,
        default=1200.0,
        help=(
            "Requested window duration used only by --inference-mode chunk. "
            "Chunks are decoded independently and mapped onto the source timeline."
        ),
    )
    parser.add_argument(
        "--energy",
        action="store_true",
        help="Split at low-energy points near each chunk end; only effective in chunk mode.",
    )
    parser.add_argument(
        "--energy-search-window-seconds",
        type=float,
        default=5.0,
        help="Search this far back from the maximum chunk end when --energy is enabled.",
    )
    parser.add_argument(
        "--energy-window-seconds",
        type=float,
        default=0.1,
        help="Frame duration for mean-square energy detection when --energy is enabled.",
    )
    parser.add_argument(
        "--energy-min-tail-seconds",
        type=float,
        default=0.0,
        help="Minimum final chunk duration with --energy; 0 disables tail adjustment.",
    )
    parser.add_argument(
        "--chunk-batch-size",
        type=int,
        default=4,
        help=(
            "Maximum chunks decoded in one padded generate() call on each GPU, "
            "including chunks of different lengths. Set to 1 only for debugging."
        ),
    )
    parser.add_argument(
        "--lhotse-channel-mode",
        choices=["first", "mixdown"],
        default="first",
        help="How a multi-channel Lhotse cut is converted to the mono model input.",
    )
    parser.add_argument(
        "--no-text-fallback",
        action="store_true",
        help="Do not emit one full-window S00 segment when the model text has no parseable timestamps.",
    )
    parser.add_argument(
        "--parse-first-line-only",
        action="store_true",
        help=(
            "Before parsing, discard the first newline and everything after it. "
            "This mitigates post-transcript repetition while leaving raw.jsonl unchanged."
        ),
    )
    parser.add_argument(
        "--shard-wait-timeout-seconds",
        type=float,
        default=86400.0,
        help="How long rank 0 waits for all rank-local result and error files.",
    )
    parser.add_argument(
        "--save-raw-output",
        action="store_true",
        help=(
            "Also save each unparsed model response to raw.jsonl in the final "
            "output directory."
        ),
    )
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing final output.")
    return parser.parse_args(argv)


def initialize_distributed() -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size < 1:
        raise ValueError(f"WORLD_SIZE must be positive, got {world_size}.")
    if not 0 <= rank < world_size:
        raise ValueError(f"RANK must be in [0, {world_size}), got {rank}.")
    if local_rank < 0:
        raise ValueError(f"LOCAL_RANK must be non-negative, got {local_rank}.")
    return DistributedContext(rank=rank, world_size=world_size, local_rank=local_rank)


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
    if getattr(args, "resume", False):
        if not getattr(args, "ms_swift_jsonl", None):
            raise ValueError("--resume requires --ms-swift-jsonl")
        if args.overwrite:
            raise ValueError("--resume and --overwrite are mutually exclusive")
    decode_mode = inference_mode(args)
    if getattr(args, "backend", "transformers") == "vllm":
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
    if not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError("--temperature must be finite and non-negative.")
    if args.top_p is not None and (not math.isfinite(args.top_p) or not 0 < args.top_p <= 1):
        raise ValueError("--top-p must be in (0, 1].")
    if args.top_k is not None and args.top_k <= 0:
        raise ValueError("--top-k must be positive.")
    if decode_mode == CHUNK_INFERENCE and (
        not math.isfinite(args.chunk_duration_seconds)
        or args.chunk_duration_seconds <= 0
    ):
        raise ValueError(
            "--chunk-duration-seconds must be positive and finite in chunk mode."
        )
    # The speaker-cache companion script reuses this common validation but
    # intentionally remains sequential and therefore has no batch option.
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


def _resample_audio(audio: Any, *, source_rate: int, target_rate: int) -> Any:
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError(f"Invalid sampling rates: source={source_rate}, target={target_rate}.")
    if source_rate == target_rate:
        return audio
    try:
        import librosa
    except ImportError as exc:  # pragma: no cover - declared project dependency.
        raise ImportError("Lhotse input with a differing sampling rate requires librosa.") from exc
    return librosa.resample(audio, orig_sr=source_rate, target_sr=target_rate)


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
        thread_name_prefix="moss-audio-loader",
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


def _build_messages(audio: Any, prompt: str) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": audio},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def _parse_model_transcript(
    runtime: Runtime,
    raw_text: str,
    args: argparse.Namespace,
) -> list[Any]:
    parser_kwargs = {}
    if getattr(args, "parse_first_line_only", False):
        parser_kwargs["first_line_only"] = True
    return runtime.parse_transcript(raw_text, **parser_kwargs)


def load_runtime(args: argparse.Namespace, context: DistributedContext) -> Runtime:
    if getattr(args, "backend", "transformers") == "vllm":
        from common.moss_vllm_inference import load_runtime as load_vllm_runtime
        return load_vllm_runtime(args, context, api=sys.modules[__name__])
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    from moss_transcribe_diarize import parse_transcript
    from moss_transcribe_diarize.inference_utils import (
        DEFAULT_PROMPT,
        dtype_from_name,
        generate_transcription,
        load_audio_item,
        resolve_device,
    )

    if context.enabled:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "torchrun data-parallel inference requires CUDA, but torch reports no CUDA device. "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
            )
        device_count = int(torch.cuda.device_count())
        if context.local_rank >= device_count:
            raise ValueError(
                f"LOCAL_RANK={context.local_rank} exceeds {device_count} visible CUDA device(s). "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
            )
        torch.cuda.set_device(context.local_rank)
        device = torch.device(f"cuda:{context.local_rank}")
    else:
        device = resolve_device(args.device)

    dtype = dtype_from_name(args.dtype)
    if device.type == "cpu":
        dtype = torch.float32
    LOG.info(
        "loading model rank=%d/%d model=%s device=%s dtype=%s",
        context.rank,
        context.world_size,
        args.model,
        device,
        dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=getattr(args, "model_revision", "main"),
        trust_remote_code=True,
        dtype="auto",
    ).to(dtype=dtype).to(device).eval()
    processor = AutoProcessor.from_pretrained(
        args.model,
        revision=getattr(args, "model_revision", "main"),
        trust_remote_code=True,
        fix_mistral_regex=True,
    )
    model.generation_config = moss_generation_config(model, processor)
    from infer_utils.adaptive_generation import install_adaptive_max_new_tokens

    adaptive_tokens_handle = install_adaptive_max_new_tokens(
        model,
        hard_limit=int(args.max_new_tokens),
        offset=int(getattr(args, "max_new_token_offset", 200)),
        context_limit=int(args.max_length),
        logger=LOG,
    )
    return Runtime(
        model=model,
        processor=processor,
        device=device,
        dtype=dtype,
        prompt=args.prompt.strip() or DEFAULT_PROMPT,
        sample_rate=int(processor.feature_extractor.sampling_rate),
        generate_transcription=generate_transcription,
        load_audio_item=load_audio_item,
        parse_transcript=parse_transcript,
        adaptive_tokens_handle=adaptive_tokens_handle,
    )


def transcribe_waveform(
    runtime: Runtime,
    audio: Any,
    *,
    duration: float,
    args: argparse.Namespace,
    raw_outputs: list[RawModelOutput] | None = None,
) -> list[HypothesisSegment]:
    if getattr(runtime, "backend", "transformers") == "vllm":
        raw = []
        try:
            return transcribe_waveform_batch(
                runtime, [audio], durations=[duration], args=args, raw_outputs=raw,
            )[0]
        finally:
            if raw_outputs is not None and raw:
                raw_outputs.append(RawModelOutput(0, 1, 0.0, float(duration), raw[0]))
    result = runtime.generate_transcription(
        runtime.model,
        runtime.processor,
        _build_messages(audio, runtime.prompt),
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.decoding == "sample",
        temperature=args.temperature if args.decoding == "sample" else None,
        top_p=args.top_p if args.decoding == "sample" else None,
        top_k=args.top_k if args.decoding == "sample" else None,
        device=runtime.device,
        dtype=runtime.dtype,
    )
    raw_text = str(result["text"])
    try:
        return _normalise_hypothesis_segments(
            _parse_model_transcript(runtime, raw_text, args),
            duration=duration,
            raw_text=raw_text,
            text_fallback=not args.no_text_fallback,
        )
    finally:
        if raw_outputs is not None:
            raw_outputs.append(
                RawModelOutput(
                    chunk_index=0,
                    num_chunks=1,
                    start=0.0,
                    duration=float(duration),
                    raw_output=raw_text,
                )
            )


def _generation_config(runtime: Runtime, args: argparse.Namespace) -> Any:
    generation_config = moss_generation_config(runtime.model, runtime.processor)
    generation_config.max_new_tokens = args.max_new_tokens
    generation_config.do_sample = args.decoding == "sample"
    if generation_config.do_sample and args.temperature is not None:
        generation_config.temperature = args.temperature
    if generation_config.do_sample and args.top_p is not None:
        generation_config.top_p = args.top_p
    if generation_config.do_sample and args.top_k is not None:
        generation_config.top_k = args.top_k
    return generation_config


def _left_pad_decoder_inputs(
    input_ids: Any,
    attention_mask: Any,
    *,
    pad_token_id: int,
) -> tuple[Any, Any, list[int]]:
    """Convert the remote processor's right padding to decoder-safe left padding."""

    if getattr(input_ids, "ndim", None) != 2:
        raise RuntimeError(
            f"Expected two-dimensional input_ids, got shape={getattr(input_ids, 'shape', None)}."
        )
    if getattr(attention_mask, "shape", None) != getattr(input_ids, "shape", None):
        raise RuntimeError(
            "input_ids and attention_mask must have identical shapes, got "
            f"{getattr(input_ids, 'shape', None)} and {getattr(attention_mask, 'shape', None)}."
        )

    width = int(input_ids.shape[1])
    prompt_lengths = [int(value) for value in attention_mask.sum(dim=1).tolist()]
    if any(length <= 0 or length > width for length in prompt_lengths):
        raise RuntimeError(
            f"Processor returned invalid prompt lengths {prompt_lengths} for width={width}."
        )

    left_input_ids = input_ids.new_full(input_ids.shape, int(pad_token_id))
    left_attention_mask = attention_mask.new_zeros(attention_mask.shape)
    for row, length in enumerate(prompt_lengths):
        active_ids = input_ids[row][attention_mask[row].bool()]
        if int(active_ids.numel()) != length:
            raise RuntimeError(
                f"attention_mask row {row} selected {int(active_ids.numel())} tokens, "
                f"expected {length}."
            )
        left_input_ids[row, width - length :] = active_ids
        left_attention_mask[row, width - length :] = 1
    return left_input_ids, left_attention_mask, prompt_lengths


def transcribe_waveform_batch(
    runtime: Runtime,
    audios: Sequence[Any],
    *,
    durations: Sequence[float],
    args: argparse.Namespace,
    rendered_text: str | None = None,
    raw_outputs: list[str] | None = None,
    raw_only: bool = False,
    generation_info: list[dict[str, Any]] | None = None,
) -> list[list[HypothesisSegment]]:
    """Decode variable-length waveforms in one left-padded model call."""

    import torch

    if len(audios) == 0:
        raise ValueError("A chunk inference batch must not be empty.")
    if len(audios) != len(durations):
        raise ValueError(
            f"Expected one duration per waveform, got {len(audios)} waveforms "
            f"and {len(durations)} durations."
        )

    rendered_text = rendered_text or render_model_input(runtime.processor, runtime.prompt)
    if getattr(runtime, "backend", "transformers") == "vllm":
        from common.moss_vllm_inference import generate_batch
        decoded_raw_outputs = generate_batch(
            runtime, audios, rendered_text=rendered_text, args=args,
            generation_info=generation_info,
        )
    else:
        use_amp = (
            runtime.device.type == "cuda"
            and runtime.dtype in (torch.float16, torch.bfloat16)
        )
        preparation_context = (
            torch.amp.autocast("cuda", dtype=runtime.dtype)
            if use_amp
            else torch.no_grad()
        )
        audio_kwargs = {"device": str(runtime.device)} if runtime.device.type == "cuda" else {}
        with preparation_context:
            inputs = runtime.processor(
                text=[rendered_text] * len(audios),
                audio=list(audios),
                max_length=args.max_length,
                audio_kwargs=audio_kwargs,
                return_tensors="pt",
            ).to(runtime.device)

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        if int(input_ids.shape[0]) != len(audios):
            raise RuntimeError(
                f"Processor returned batch size {int(input_ids.shape[0])}, expected {len(audios)}."
            )
        prompt_width = int(input_ids.shape[1])
        generation_config = _generation_config(runtime, args)
        pad_token_id = generation_config.pad_token_id
        input_ids, attention_mask, prompt_lengths = _left_pad_decoder_inputs(
            input_ids,
            attention_mask,
            pad_token_id=int(pad_token_id),
        )
        LOG.debug(
            "prepared left-padded decoder batch size=%d width=%d prompt_lengths=%s",
            len(audios),
            prompt_width,
            prompt_lengths,
        )

        generate_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "input_features": inputs["input_features"],
            "audio_feature_lengths": inputs["audio_feature_lengths"],
            "audio_chunk_mapping": inputs["audio_chunk_mapping"],
            "generation_config": generation_config,
        }
        generate_kwargs["eos_token_id"] = generate_kwargs["generation_config"].eos_token_id
        generation_context = (
            torch.amp.autocast("cuda", dtype=runtime.dtype)
            if use_amp
            else torch.no_grad()
        )
        with torch.inference_mode(), generation_context:
            outputs = runtime.model.generate(**generate_kwargs)

        sequences = getattr(outputs, "sequences", outputs)
        if getattr(sequences, "ndim", None) != 2 or int(sequences.shape[0]) != len(audios):
            raise RuntimeError(
                "Model generate() returned an unexpected sequence shape: "
                f"{getattr(sequences, 'shape', None)}."
            )

        decoded_raw_outputs: list[str] = []
        for item_index in range(len(durations)):
            try:
                generated_ids = sequences[item_index][prompt_width:]
                raw_text = runtime.processor.tokenizer.decode(
                    generated_ids,
                    skip_special_tokens=True,
                )
                decoded_raw_outputs.append(raw_text)
                if generation_info is not None:
                    token_ids = generated_ids.tolist()
                    eos = generation_config.eos_token_id
                    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
                    first_eos = next((i for i, token in enumerate(token_ids) if token in eos_ids), None)
                    generation_info.append({
                        "input_tokens": prompt_lengths[item_index],
                        "generated_tokens": first_eos + 1 if first_eos is not None else len(token_ids),
                        "finish_reason": "eos" if first_eos is not None else "length",
                        "is_truncated": first_eos is None,
                    })
            except Exception as exc:
                raise _BatchItemInferenceError(
                    item_index,
                    exc,
                    batch_raw_outputs=decoded_raw_outputs,
                ) from exc

    if raw_only:
        if raw_outputs is not None:
            raw_outputs.extend(decoded_raw_outputs)
        return [[] for _ in durations]

    prepared: list[list[HypothesisSegment]] = []
    for item_index, (duration, raw_text) in enumerate(
        zip(durations, decoded_raw_outputs)
    ):
        try:
            normalized_text = raw_text.strip()
            prepared.append(
                _normalise_hypothesis_segments(
                    _parse_model_transcript(runtime, raw_text, args),
                    duration=float(duration),
                    raw_text=normalized_text,
                    text_fallback=not args.no_text_fallback,
                )
            )
        except Exception as exc:
            raise _BatchItemInferenceError(
                item_index,
                exc,
                raw_output=raw_text,
                batch_raw_outputs=decoded_raw_outputs,
            ) from exc
    if raw_outputs is not None:
        raw_outputs.extend(decoded_raw_outputs)
    return prepared


def render_model_input(processor: Any, prompt: str) -> str:
    """Render the prompt once for exact pre-inference length estimation."""

    return processor.apply_chat_template(
        _build_messages("", prompt),
        tokenize=False,
        add_generation_prompt=True,
    )


def _audio_token_count(processor: Any, num_samples: int) -> int:
    """Return the number of merged Whisper tokens for a waveform length."""

    if num_samples <= 0:
        raise ValueError(f"Audio sample count must be positive, got {num_samples}.")
    feature_extractor = processor.feature_extractor
    feature_chunk_samples = int(feature_extractor.n_samples)
    stride = (
        int(feature_extractor.hop_length)
        * 2  # Whisper encoder convolution stride.
        * int(processor.audio_merge_size)
    )
    if feature_chunk_samples <= 0 or stride <= 0:
        raise ValueError(
            "Invalid processor audio geometry: "
            f"n_samples={feature_chunk_samples}, stride={stride}."
        )
    count = 0
    for start in range(0, num_samples, feature_chunk_samples):
        length = min(feature_chunk_samples, num_samples - start)
        count += (length - 1) // stride + 1
    return count


def model_input_length(processor: Any, rendered_text: str, num_audio_samples: int) -> int:
    """Compute the expanded prompt length without extracting audio features."""

    expand_audio_token = getattr(processor, "_expand_audio_token", None)
    if expand_audio_token is None:
        raise RuntimeError(
            "The loaded processor does not expose _expand_audio_token; "
            "cannot enforce --max-length before chunk inference."
        )
    input_ids = expand_audio_token(
        rendered_text,
        num_audio_tokens=_audio_token_count(processor, num_audio_samples),
        max_length=sys.maxsize,
    )
    return len(input_ids)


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
    if input_length > int(args.max_length):
        raise ValueError(
            f"full-cut input {identity!r} has input_length={input_length}, exceeding "
            f"--max-length={args.max_length}; use --inference-mode chunk or raise the limit."
        )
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
        return [(segments, None) for segments in results]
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
    """Find the largest positive chunk whose expanded prompt fits max_length."""

    if requested_chunk_samples <= 0:
        raise ValueError("requested_chunk_samples must be positive.")

    def fits(chunk_samples: int) -> bool:
        return model_input_length(processor, rendered_text, chunk_samples) <= max_length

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
        adaptive_tokens_handle = getattr(runtime, "adaptive_tokens_handle", None)
        if adaptive_tokens_handle is not None:
            adaptive_tokens_handle.close()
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


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run(parse_args(), initialize_distributed())


if __name__ == "__main__":
    main()
