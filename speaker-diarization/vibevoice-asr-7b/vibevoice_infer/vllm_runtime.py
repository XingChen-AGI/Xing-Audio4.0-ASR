"""Offline vLLM adapter for the original VibeVoice-ASR 7B checkpoint.

Uses the local ``vibevoice_legacy`` model on vLLM 0.26 / Transformers 5.
Audio encoding stays in vLLM. No runtime imports are needed for CLI help.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from .transcript import parse_transcript, _normalise_hypothesis_segments, _parse_model_transcript
from .data_types import Runtime
from .recovery import find_repetition, sampling_values


LOG = logging.getLogger(__name__)
AUDIO_PLACEHOLDER = "<|AUDIO|>"
SYSTEM_PROMPT = "You are a helpful assistant that transcribes audio input into text output in JSON format."


@dataclass(frozen=True)
class PromptSpec:
    """Defer the duration-dependent prompt until the waveform length is known."""

    user_prompt: str = ""


class Processor:
    def __init__(self, tokenizer, *, compress_ratio=3200, sample_rate=24000, context_info="", normalizer=None):
        if compress_ratio <= 0 or sample_rate != 24000:
            raise ValueError("VibeVoice requires 24 kHz audio and a positive compression ratio")
        self.tokenizer = tokenizer
        self.compress_ratio = int(compress_ratio)
        self.sample_rate = int(sample_rate)
        self.context_info = context_info.strip()
        self.normalizer = normalizer

    def validate_tokenizer(self):
        # These are the speech IDs used by the released ASR weights. Checking
        # only <|AUDIO|> lets incorrect base-Qwen tokenizers silently degrade ASR.
        required = {
            "<|object_ref_start|>": 151646,
            "<|object_ref_end|>": 151647,
            "<|box_start|>": 151648,
            AUDIO_PLACEHOLDER: 151665,
            "<|im_end|>": 151645,
        }
        for token, expected in required.items():
            if self.tokenizer.encode(token, add_special_tokens=False) != [expected]:
                raise ValueError(
                    f"Invalid VibeVoice tokenizer for {token!r}; generate tokenizer files "
                    "with python vibevoice-infer/prepare_tokenizer.py --output DIR "
                    "and pass --tokenizer DIR (see README.md)"
                )
        if self.tokenizer.encode("\n", add_special_tokens=False) != [198]:
            raise ValueError("VibeVoice requires the Qwen newline token (198)")

    def chat_prompt(self, user: str) -> str:
        return (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        )

    def prompt_ids(self, rendered: str | PromptSpec, num_samples: int) -> list[int]:
        if num_samples <= 0:
            raise ValueError("VibeVoice requires a non-empty mono waveform")
        if isinstance(rendered, PromptSpec):
            suffix = rendered.user_prompt.strip()
            if not suffix:
                duration = num_samples / self.sample_rate
                extra = f", with extra info: {self.context_info}\n\nPlease" if self.context_info else ", please"
                suffix = (
                    f"This is a {duration:.2f} seconds audio{extra} transcribe it with these keys: "
                    "Start time, End time, Speaker ID, Content"
                )
            elif self.context_info:
                suffix += f"\n\nExtra info: {self.context_info}"
            # The plugin expands the placeholder INCLUDING its trailing newline.
            rendered = self.chat_prompt(AUDIO_PLACEHOLDER + suffix)
        ids = self.tokenizer.encode(rendered, add_special_tokens=False)
        placeholder_id = self.tokenizer.convert_tokens_to_ids(AUDIO_PLACEHOLDER)
        if ids.count(placeholder_id) != 1:
            raise ValueError("Each VibeVoice request must contain exactly one <|AUDIO|> placeholder")
        return ids

    def expanded_length(self, prompt_ids: list[int], num_samples: int) -> int:
        # One placeholder becomes speech_start + ceil(samples/3200) speech_pad
        # + speech_end + newline. Match the local plugin's prompt expansion.
        features = (num_samples + self.compress_ratio - 1) // self.compress_ratio
        return len(prompt_ids) + features + 2


def render_model_input(processor, prompt: str) -> PromptSpec:
    return PromptSpec(user_prompt=prompt)


def model_input_length(processor: Processor, rendered_text, num_audio_samples: int) -> int:
    return processor.expanded_length(
        processor.prompt_ids(rendered_text, num_audio_samples), num_audio_samples,
    )


def resolve_model(args) -> tuple[str, dict]:
    path = Path(args.model).expanduser()
    if not path.is_dir():
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(args.model, revision=args.model_revision))
    if (path / "adapter_config.json").exists() or any(path.glob("adapter_model.*")):
        raise ValueError("Use a complete VibeVoice-ASR checkpoint; standalone LoRA adapters are unsupported")
    with (path / "config.json").open(encoding="utf-8") as stream:
        config = json.load(stream)
    if config.get("model_type") != "vibevoice" or not set(config.get("architectures", [])).intersection({"VibeVoice", "VibeVoiceForASRTraining"}):
        raise ValueError(
            "Expected the original microsoft/VibeVoice-ASR (7B) checkpoint, "
            "with architecture VibeVoiceForASRTraining. Converted VibeVoice-ASR-HF, "
            "TTS and streaming checkpoints use different inference paths."
        )
    return str(path), config


def resolve_tokenizer(source) -> str:
    value = str(source)
    path = Path(value).expanduser()
    hint = "Run python vibevoice-infer/prepare_tokenizer.py --output DIR, then pass --tokenizer DIR."
    if path.is_dir():
        path = path.resolve()
        if not (path / "tokenizer_config.json").is_file():
            raise ValueError(f"Tokenizer files are missing in {path}. {hint}")
        return str(path)
    if path.exists():
        raise NotADirectoryError(f"Tokenizer must be a directory: {path.resolve()}")
    # An HF ID is also syntactically a relative path. Existing parents and
    # explicit prefixes identify local intent while allowing org/tokenizer IDs.
    if path.is_absolute() or value.startswith(("./", "../", "~")) or path.parent.is_dir():
        raise FileNotFoundError(
            f"Tokenizer directory does not exist: {path.resolve()} (cwd={Path.cwd()}). {hint}"
        )
    return value


def pin_gpu(args, context):
    tp = args.vllm_tensor_parallel_size
    if context.enabled and tp != 1:
        raise ValueError("torchrun uses one vLLM replica per GPU; use a single process for tensor parallelism")
    if not context.enabled and args.device == "auto":
        return
    device = f"cuda:{context.local_rank}" if context.enabled else args.device
    if device == "cuda":
        device = "cuda:0"
    if not device.startswith("cuda:"):
        raise ValueError("VibeVoice vLLM inference requires a CUDA device")
    index = int(device.split(":", 1)[1])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = [part.strip() for part in visible.split(",")] if visible is not None else None
    if index < 0 or (devices is not None and (index >= len(devices) or not devices[index] or devices[index] == "-1")):
        raise ValueError("CUDA device index exceeds CUDA_VISIBLE_DEVICES")
    if tp != 1:
        raise ValueError("Use --device auto and CUDA_VISIBLE_DEVICES to select GPUs for tensor parallelism")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[index] if devices is not None else str(index)


def validate_tensor_parallel(config: dict, size: int):
    """Check Qwen2 attention/MLP partitioning before importing the GPU runtime."""
    if size < 1:
        raise ValueError("--vllm-tensor-parallel-size must be positive")
    decoder = config.get("decoder_config") or config.get("text_config") or {}
    heads = decoder.get("num_attention_heads")
    if heads is None:
        return  # Leave configurations without explicit geometry to vLLM.
    heads = int(heads)
    kv_heads = int(decoder.get("num_key_value_heads") or heads)
    intermediate = decoder.get("intermediate_size")
    intermediate = int(intermediate) if intermediate is not None else None
    if heads <= 0 or kv_heads <= 0:
        raise ValueError("Decoder attention head counts must be positive")

    def supported(tp):
        return (heads % tp == 0 and (kv_heads % tp == 0 or tp % kv_heads == 0)
                and (intermediate is None or intermediate % tp == 0))

    if not supported(size):
        choices = ", ".join(str(tp) for tp in range(1, heads + 1) if supported(tp))
        raise ValueError(
            f"--vllm-tensor-parallel-size {size} is incompatible with this checkpoint: "
            f"{heads} attention heads, {kv_heads} KV heads, intermediate_size={intermediate}. "
            f"Compatible tensor parallel sizes: {choices}. "
            "Choose a supported size in a single process, or use torchrun with "
            "--vllm-tensor-parallel-size 1 for one replica per GPU. "
            "Do not change checkpoint head counts to bypass this check."
        )


def load_runtime(args, context):
    # Check explicit local paths before model downloads or runtime imports.
    tokenizer_path = resolve_tokenizer(args.tokenizer) if args.tokenizer else None
    # Pin before ANY import that could initialize CUDA, including plugin imports.
    pin_gpu(args, context)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    model_path, config = resolve_model(args)
    validate_tensor_parallel(config, args.vllm_tensor_parallel_size)
    tokenizer_path = tokenizer_path or resolve_tokenizer(model_path)
    from vibevoice_legacy import configure_plugins, register

    configure_plugins()
    try:
        import torch
        from transformers import AutoTokenizer
        from vllm import LLM
        from vibevoice_legacy.audio import AudioNormalizer
    except ImportError as exc:
        raise ImportError("Install the VibeVoice vLLM runtime described in README.md") from exc

    from .audio_io import load_audio_source
    from .distributed import isolated_vllm_environment

    # The config restores registration when deserialized in spawned workers.
    # Keep registration and engine initialization out of torchrun rendezvous.
    with isolated_vllm_environment():
        register()
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        processor = Processor(
            tokenizer,
            compress_ratio=int(config.get("speech_tok_compress_ratio", 3200)),
            sample_rate=int(config.get("target_sample_rate", 24000)),
            context_info=args.context_info,
            normalizer=AudioNormalizer(),
        )
        processor.validate_tokenizer()
        LOG.info("loading rank=%d/%d model=%s CUDA_VISIBLE_DEVICES=%s", context.rank, context.world_size, model_path, os.environ.get("CUDA_VISIBLE_DEVICES"))
        model = LLM(
            model=model_path, tokenizer=tokenizer_path, trust_remote_code=True,
            dtype={"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[args.dtype],
            tensor_parallel_size=args.vllm_tensor_parallel_size,
            max_model_len=args.max_length,
            max_num_seqs=max(args.batch_size, args.chunk_batch_size, 1),
            gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            enforce_eager=args.vllm_enforce_eager,
            enable_prefix_caching=False, enable_chunked_prefill=True,
            limit_mm_per_prompt={"audio": 1}, seed=args.seed,
            generation_config="vllm",
        )
    return Runtime(
        model=model, processor=processor, device=torch.device("cuda:0"),
        dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype],
        prompt=args.prompt.strip(), sample_rate=processor.sample_rate,
        load_audio_item=load_audio_source,
        parse_transcript=parse_transcript, backend="vllm",
    )


def generate_batch(runtime, audios, *, rendered_text, args, generation_info=None, seeds=None):
    """Generate once for all rows, then requeue only rows with repetition.

    With generation_info, exhausted rows carry an error alongside their last
    response; callers can retain successful rows without regenerating them.
    """
    import numpy as np
    from vllm import SamplingParams
    from vllm.sampling_params import RepetitionDetectionParams

    if not len(audios):
        raise ValueError("An inference batch must not be empty")
    templates = (
        [rendered_text] * len(audios)
        if isinstance(rendered_text, (str, PromptSpec)) else list(rendered_text)
    )
    if len(templates) != len(audios) or (seeds is not None and len(seeds) != len(audios)):
        raise ValueError("Each waveform must have one prompt and seed")
    processor = runtime.processor
    requests, lengths, budgets = [], [], []
    for audio, rendered in zip(audios, templates):
        waveform = np.asarray(audio, dtype=np.float32)
        if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
            raise ValueError("VibeVoice requires a non-empty, finite mono waveform")
        ids = processor.prompt_ids(rendered, len(waveform))
        length = processor.expanded_length(ids, len(waveform))
        budget = min(args.max_new_tokens, length + args.max_new_token_offset, args.max_length - length)
        if budget < 1:
            raise ValueError("Expanded VibeVoice audio prompt leaves no completion budget")
        if processor.normalizer is not None:
            waveform = processor.normalizer(waveform)
        requests.append({
            "prompt_token_ids": ids,
            "multi_modal_data": {"audio": (np.ascontiguousarray(waveform, dtype=np.float32), runtime.sample_rate)},
        })
        lengths.append(length)
        budgets.append(budget)

    base_seeds = list(seeds) if seeds is not None else [args.seed] * len(audios)
    # vLLM 0.26 can stop long token loops before max_tokens. This conservative
    # 10..40-token guard complements the official 10..40-character text check.
    detection = (RepetitionDetectionParams(min_pattern_size=10, max_pattern_size=40, min_count=10)
                 if args.repetition_check else None)

    def submit(indices, retry):
        try:
            parameters = [SamplingParams(
                **sampling_values(args, base_seeds[index], retry), max_tokens=budgets[index],
                stop_token_ids=[processor.tokenizer.convert_tokens_to_ids("<|im_end|>")],
                skip_special_tokens=True, repetition_detection=detection,
            ) for index in indices]
            outputs = runtime.model.generate(
                [requests[index] for index in indices], sampling_params=parameters, use_tqdm=False,
            )
            if len(outputs) != len(indices) or any(len(output.outputs) != 1 for output in outputs):
                raise RuntimeError("vLLM returned an unexpected number of responses")
            return [(index, output.outputs[0]) for index, output in zip(indices, outputs)]
        except Exception as exc:
            # Initial engine failures retain the caller's existing isolation
            # policy. Retry failures split only the still-pending requests.
            if retry == 0:
                raise
            if len(indices) == 1:
                return [(indices[0], exc)]
            middle = len(indices) // 2
            LOG.warning("retry batch failed; splitting %d pending requests: %s", len(indices), exc)
            return submit(indices[:middle], retry) + submit(indices[middle:], retry)

    texts = [""] * len(audios)
    metadata = [{} for _ in audios]
    history = [[] for _ in audios]
    pending = list(range(len(audios)))
    for retry in range(args.max_retries + 1):
        again = []
        for index, completion in submit(pending, retry):
            attempt = dict(attempt=retry + 1, max_tokens=budgets[index],
                           **sampling_values(args, base_seeds[index], retry))
            history[index].append(attempt)
            if isinstance(completion, Exception):
                attempt["error"] = str(completion)
                metadata[index].update(error=f"Retry {retry} generation failed: {completion}", finish_reason="error")
                continue
            texts[index] = completion.text
            reason = None
            if args.repetition_check:
                if (getattr(completion, "stop_reason", None) == "repetition_detected"
                        or completion.finish_reason == "repetition"):
                    reason = "vLLM token repetition detector"
                else:
                    reason = find_repetition(completion.text)
            attempt.update(
                generated_tokens=len(completion.token_ids), finish_reason=completion.finish_reason,
                repetition=reason,
            )
            metadata[index] = dict(
                input_tokens=lengths[index], generated_tokens=len(completion.token_ids),
                finish_reason="eos" if completion.finish_reason == "stop" else completion.finish_reason,
                is_truncated=completion.finish_reason == "length",
            )
            if reason is not None:
                if retry < args.max_retries:
                    again.append(index)
                    values = sampling_values(args, base_seeds[index], retry + 1)
                    LOG.warning(
                        "repetition_retry request_index=%d retry=%d/%d temperature=%g "
                        "top_p=%g top_k=%d repetition_penalty=%g seed=%d reason=%s",
                        index, retry + 1, args.max_retries, values["temperature"], values["top_p"],
                        values["top_k"], values["repetition_penalty"], values["seed"], reason,
                    )
                else:
                    error = f"Repetition detected after {retry} retries: {reason}"
                    metadata[index].update(error=error, finish_reason="repetition", repetition_detected=True)
                    LOG.error("repetition_exhausted request_index=%d %s", index, error)
        pending = again
        if not pending:
            break

    for info, attempts in zip(metadata, history):
        if len(attempts) > 1 or "error" in info:
            info.update(
                retry_count=len(attempts) - 1, generation_attempts=attempts,
                total_generated_tokens=sum(attempt.get("generated_tokens", 0) for attempt in attempts),
            )
    if generation_info is not None:
        generation_info.extend(metadata)
    else:
        for info in metadata:
            if "error" in info:
                raise RuntimeError(info["error"])
    return texts


def transcribe_waveform_batch(
    runtime, audios, *, durations, args, rendered_text=None,
    raw_outputs=None, raw_only=False, generation_info=None,
):
    if not len(audios) or len(audios) != len(durations):
        raise ValueError("Expected a non-empty batch with one duration per waveform")
    info = []
    texts = generate_batch(
        runtime, audios,
        rendered_text=rendered_text if rendered_text is not None else render_model_input(runtime.processor, runtime.prompt),
        args=args, generation_info=info,
    )
    if generation_info is not None:
        generation_info.extend(info)
    if raw_outputs is not None:
        raw_outputs.extend(texts)
    results = []
    for duration, text, metadata in zip(durations, texts, info):
        if "error" in metadata:
            results.append(RuntimeError(metadata["error"]))
            continue
        if raw_only:
            results.append([])
            continue
        try:
            results.append(_normalise_hypothesis_segments(
                _parse_model_transcript(runtime, text, args),
                duration=float(duration), raw_text=text.strip(),
                text_fallback=not args.no_text_fallback,
            ))
        except Exception as exc:
            results.append(exc)
    return results
