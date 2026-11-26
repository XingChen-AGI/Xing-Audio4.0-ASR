"""Request, result and runtime types shared by the inference stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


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
    load_audio_item: Any
    parse_transcript: Any
    backend: str = "vllm"
