"""Native vLLM MOSS inference, using the Megatron GSPO rollout conventions."""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


@contextmanager
def isolated_vllm_environment():
    """Keep independent vLLM workers out of torchrun's rendezvous/store.

    In particular, TORCHELASTIC_USE_AGENT_STORE=True makes even rank zero
    connect as a TCPStore client at vLLM's fresh port, where no server exists.
    Restore the parent's environment for subsequent application collectives.
    """
    identity_keys = {
        "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE",
        "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK", "ROLE_WORLD_SIZE",
        "ROLE_NAME", "MASTER_ADDR", "MASTER_PORT",
    }
    saved = {
        key: os.environ.pop(key)
        for key in list(os.environ)
        if key in identity_keys or key.startswith("TORCHELASTIC_")
    }
    try:
        yield
    finally:
        os.environ.update(saved)


def resolve_model(args):
    """Resolve a complete HF snapshot; never silently load an adapter's base."""
    path = Path(args.model).expanduser()
    if not path.is_dir():
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(args.model, revision=args.model_revision))
    if (path / "adapter_config.json").exists() or any(path.glob("adapter_model.*")):
        raise ValueError("vLLM MOSS inference does not support LoRA/adapter checkpoints; use the original model or a full GSPO HF export")
    if not (path / "config.json").is_file():
        raise ValueError("Expected a complete Hugging Face model directory; export the GSPO MCore checkpoint to HF safetensors first")
    return str(path)


def load_runtime(args, context, *, api):
    model_path = resolve_model(args)
    tp = args.vllm_tensor_parallel_size
    if context.enabled and tp != 1:
        raise ValueError("torchrun uses one vLLM replica per GPU; use a single process for vLLM tensor parallelism")
    # Pin each data-parallel engine before importing CUDA/vLLM. vLLM workers
    # must not inherit torchrun's process-group identity.
    if context.enabled or args.device != "auto":
        device = f"cuda:{context.local_rank}" if context.enabled else args.device
        if device == "cuda":
            device = "cuda:0"
        if not device.startswith("cuda:"):
            raise ValueError("vLLM MOSS inference requires a CUDA device")
        index = int(device.split(":", 1)[1])
        if index < 0:
            raise ValueError("CUDA device index must be non-negative")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = visible.split(",") if visible is not None else None
        if devices is not None and index >= len(devices):
            raise ValueError("CUDA device index exceeds CUDA_VISIBLE_DEVICES")
        if tp != 1:
            raise ValueError("Use --device auto and CUDA_VISIBLE_DEVICES to select GPUs for tensor parallelism")
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[index] if devices else str(index)
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    import torch
    from transformers import AutoProcessor
    from vllm import LLM
    from vllm.model_executor.models.moss_transcribe_diarize import MossTranscribeDiarizeWhisperEncoder
    from moss_transcribe_diarize import parse_transcript
    from moss_transcribe_diarize.inference_utils import DEFAULT_PROMPT, load_audio_item

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, fix_mistral_regex=True)
    # Same encoder microbatch bound as Megatron GSPO, including startup profiling.
    original = MossTranscribeDiarizeWhisperEncoder.__init__

    def initialize(encoder, *positional, **keywords):
        original(encoder, *positional, **keywords)
        encoder.max_encoder_batch = 4

    with isolated_vllm_environment():
        with patch.object(MossTranscribeDiarizeWhisperEncoder, "__init__", initialize):
            model = LLM(
                model=model_path, trust_remote_code=True,
                dtype={"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[args.dtype],
                tensor_parallel_size=tp, max_model_len=args.max_length,
                max_num_seqs=max(args.batch_size, args.chunk_batch_size, 1),
                gpu_memory_utilization=args.vllm_gpu_memory_utilization,
                enforce_eager=args.vllm_enforce_eager,
                limit_mm_per_prompt={"audio": 1}, seed=args.seed,
                generation_config="vllm",
            )
    return api.Runtime(
        model=model, processor=processor, device=torch.device("cuda:0"),
        dtype={"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype],
        prompt=args.prompt.strip() or DEFAULT_PROMPT,
        sample_rate=int(processor.feature_extractor.sampling_rate),
        generate_transcription=None, load_audio_item=load_audio_item,
        parse_transcript=parse_transcript, backend="vllm",
    )


def generate_batch(runtime, audios, *, rendered_text, args, generation_info=None, seeds=None):
    import torch
    from vllm import SamplingParams
    from common.moss_vllm import expanded_prompt_length
    from infer_utils.moss_generation import MOSS_EOS_TOKEN_ID

    tokenizer = runtime.processor.tokenizer
    if tokenizer.convert_tokens_to_ids("<|im_end|>") != MOSS_EOS_TOKEN_ID:
        raise ValueError("Unexpected MOSS end-of-turn token")
    texts = [rendered_text] * len(audios) if isinstance(rendered_text, str) else rendered_text
    if len(texts) != len(audios) or (seeds is not None and len(seeds) != len(audios)):
        raise ValueError("Each audio must have one prompt and seed")
    requests, parameters, lengths = [], [], []
    for index, (audio, text) in enumerate(zip(audios, texts)):
        prompt_ids = tokenizer.encode(text, add_special_tokens=False)
        length = expanded_prompt_length(runtime.processor, {
            "input_ids": prompt_ids, "audios": [(audio, runtime.sample_rate)],
        })
        budget = min(args.max_new_tokens, length + args.max_new_token_offset, args.max_length - length)
        if budget < 1:
            raise ValueError("Expanded audio prompt leaves no completion budget")
        lengths.append(length)
        requests.append({"prompt_token_ids": prompt_ids, "multi_modal_data": {"audio": (audio, runtime.sample_rate)}})
        parameters.append(SamplingParams(
            max_tokens=budget,
            temperature=args.temperature if args.decoding == "sample" else 0.0,
            top_p=args.top_p if args.decoding == "sample" and args.top_p is not None else 1.0,
            top_k=args.top_k if args.decoding == "sample" and args.top_k is not None else -1,
            stop_token_ids=[MOSS_EOS_TOKEN_ID], skip_special_tokens=True,
            # Raw mining sets Torch's seed for each sample/candidate.
            seed=seeds[index] if seeds is not None else (
                torch.initial_seed() % (2**32) if getattr(args, "ms_swift_jsonl", None) else args.seed
            ),
        ))
    outputs = runtime.model.generate(requests, sampling_params=parameters, use_tqdm=False)
    if len(outputs) != len(audios) or any(len(output.outputs) != 1 for output in outputs):
        raise RuntimeError("vLLM returned an unexpected number of responses")
    texts = []
    for length, output in zip(lengths, outputs):
        completion = output.outputs[0]
        texts.append(completion.text)
        if generation_info is not None:
            generation_info.append({
                "input_tokens": length, "generated_tokens": len(completion.token_ids),
                "finish_reason": "eos" if completion.finish_reason == "stop" else completion.finish_reason,
                "is_truncated": completion.finish_reason == "length",
            })
    return texts
