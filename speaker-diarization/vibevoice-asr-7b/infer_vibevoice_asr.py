#!/usr/bin/env python3
"""VibeVoice-ASR offline inference CLI and importable recognizer."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from vibevoice_infer import pipeline as infer


FULL_CUT_INFERENCE = infer.FULL_CUT_INFERENCE
CHUNK_INFERENCE = infer.CHUNK_INFERENCE
INFERENCE_MODES = infer.INFERENCE_MODES


def parse_args(
    argv: Sequence[str] | None = None, *, require_input: bool = True,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-GPU data-parallel VibeVoice-ASR 7B inference with offline vLLM.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local model directory.")
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--backend", choices=["vllm"], default="vllm")
    parser.add_argument("--vllm-tensor-parallel-size", type=int, default=1,
                        help="Tensor parallelism in one process; original 7B supports 1, 2 or 4. Use 1 with torchrun.")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--vllm-enforce-eager", action="store_true")
    source = parser.add_mutually_exclusive_group(required=require_input)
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
    parser.add_argument("--prompt", default="", help="Overrides the default VibeVoice transcription instruction.")
    parser.add_argument("--device", default="auto", help="Single-process device. torchrun always maps rank to cuda:LOCAL_RANK.")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--max-length", type=int, default=65536)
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
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        help="Multiplicative repetition penalty, also active during greedy decoding; 1 disables it.")
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    parser.add_argument("--no-repetition-check", dest="repetition_check", action="store_false",
                        help="Disable repetition detection, early stopping and recovery.")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="Extra attempts per repeating request; 0 detects repetition but does not retry.")
    parser.add_argument("--retry-temperature", type=float, default=0.2)
    parser.add_argument("--retry-temperature-step", type=float, default=0.1)
    parser.add_argument("--retry-top-p", type=float, default=0.95)
    parser.add_argument("--retry-top-k", type=int, nargs="+", default=[50, 100, 200],
                        help="Top-k per retry; reuse the final value if retries exceed this list.")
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
            "Maximum chunks decoded in one packed vLLM generate() call on each GPU, "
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
    parser.add_argument(
        "--tokenizer", default="",
        help="Directory/ID containing generated VibeVoice tokenizer files; defaults to the model directory.",
    )
    parser.add_argument(
        "--context-info", "--hotwords", dest="context_info", default="",
        help="Optional VibeVoice recognition context/hotwords (Kaldi/Lhotse only).",
    )
    return parser.parse_args(argv)


class VibeVoiceASR:
    """Reuse one vLLM runtime; options use the CLI's underscore names/defaults."""

    def __init__(self, model, tokenizer="", **options):
        self.args = parse_args(
            ["--model", str(model), "--tokenizer", str(tokenizer)], require_input=False,
        )
        for name, value in options.items():
            if not hasattr(self.args, name):
                raise TypeError(f"Unknown inference option: {name}")
            setattr(self.args, name, value)
        infer.validate_args(self.args)
        self.runtime = infer.load_runtime(self.args, infer.initialize_distributed())

    def transcribe(self, audio, *, sampling_rate=24000):
        """Return timestamped speaker segments from a path or mono waveform.

        sampling_rate specifies the input rate for arrays; files use their own
        sample rate. Chunk options follow the same behavior as the CLI.
        """
        import numpy as np
        from vibevoice_infer.audio_io import load_audio_source, resample_audio

        if isinstance(audio, (str, Path)):
            waveform = load_audio_source(audio, sampling_rate=self.runtime.sample_rate)
        else:
            waveform = np.asarray(audio, dtype=np.float32)
            if waveform.ndim != 1:
                raise ValueError("Expected a mono waveform")
            waveform = resample_audio(
                waveform, source_rate=sampling_rate, target_rate=self.runtime.sample_rate,
            )
        return infer.transcribe_waveform_by_mode(
            self.runtime, waveform, declared_duration=len(waveform) / self.runtime.sample_rate,
            args=self.args,
        )


def run(args, context=None):
    return infer.run(args, context if context is not None else infer.initialize_distributed())


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run(parse_args())


if __name__ == "__main__":
    main()
