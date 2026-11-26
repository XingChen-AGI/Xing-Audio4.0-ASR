"""Map original safetensors names at load time; never rewrite checkpoint files."""

from __future__ import annotations

import re


def map_weight_name(name: str) -> str | None:
    if name.startswith("model.acoustic_tokenizer.decoder."):
        return None  # This waveform decoder is not used for ASR.
    for old, new in (
        ("model.language_model.", "language_model.model."),
        ("lm_head.", "language_model.lm_head."),
        ("model.acoustic_connector.", "audio_encoder.acoustic_connector."),
        ("model.semantic_connector.", "audio_encoder.semantic_connector."),
    ):
        if name.startswith(old):
            return new + name[len(old):]
    match = re.fullmatch(r"model\.(acoustic|semantic)_tokenizer\.encoder\.(.+)", name)
    if match is None:
        raise ValueError(f"Unexpected original VibeVoice-ASR weight: {name}")
    modality, key = match.groups()
    downsample = re.fullmatch(r"downsample_layers\.(\d+)\.0\.conv\.conv\.(weight|bias)", key)
    stage = re.fullmatch(r"stages\.(\d+)\.(\d+)\.(.+)", key)
    if downsample:
        index, parameter = downsample.groups()
        index = int(index)
        key = f"stem.conv.conv.{parameter}" if index == 0 else f"conv_layers.{index - 1}.conv.conv.{parameter}"
    elif stage:
        index, block, parameter = stage.groups()
        index = int(index)
        parameter = parameter.replace("mixer.conv.conv.conv.", "mixer.conv.")
        prefix = "stem" if index == 0 else f"conv_layers.{index - 1}"
        key = f"{prefix}.stage.{block}.{parameter}"
    elif key.startswith("head.conv.conv."):
        key = key.replace("head.conv.conv.", "head.conv.", 1)
    else:
        raise ValueError(f"Unexpected original VibeVoice encoder weight: {name}")
    return f"audio_encoder.{modality}_encoder.{key}"


def mapped_weights(weights):
    for name, weight in weights:
        target = map_weight_name(name)
        if target is not None:
            yield target, weight
