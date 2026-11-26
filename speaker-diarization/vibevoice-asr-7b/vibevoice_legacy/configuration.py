"""Read original config.json without importing Microsoft's Transformers-4 code."""

from __future__ import annotations

import copy
import math

from transformers import PreTrainedConfig, Qwen2Config
from transformers.models.vibevoice_acoustic_tokenizer.configuration_vibevoice_acoustic_tokenizer import (
    VibeVoiceAcousticTokenizerEncoderConfig,
)


def encoder_config(legacy: dict) -> VibeVoiceAcousticTokenizerEncoderConfig:
    """Translate encoder geometry; the weight tensors are loaded unchanged."""
    legacy = copy.deepcopy(legacy)
    supported = {
        "causal": True, "conv_norm": "none", "conv_bias": True,
        "pad_mode": "constant", "disable_last_norm": True,
        "layernorm": "RMSNorm", "layernorm_elementwise_affine": True,
        "mixer_layer": "depthwise_conv",
    }
    for key, expected in supported.items():
        if legacy.get(key, expected) != expected:
            raise ValueError(f"Unsupported original VibeVoice encoder setting {key}={legacy[key]!r}")
    ratios = list(reversed(legacy.get("encoder_ratios", [8, 5, 5, 4, 2, 2])))
    depths = legacy.get("encoder_depths", "3-3-3-3-3-3-8")
    depths = [int(value) for value in depths.split("-")] if isinstance(depths, str) else list(depths)
    if len(depths) != len(ratios) + 1 or any(value <= 0 for value in [*ratios, *depths]):
        raise ValueError("Invalid original VibeVoice encoder depths/ratios")
    kernel = int(legacy.get("kernel_size", 7))
    if int(legacy.get("last_kernel_size", kernel)) != kernel:
        raise ValueError("Different stem/head kernel sizes are unsupported")
    return VibeVoiceAcousticTokenizerEncoderConfig(
        channels=int(legacy.get("channels", 1)),
        hidden_size=int(legacy.get("vae_dim", 64)),
        num_filters=int(legacy.get("encoder_n_filters", 32)),
        downsampling_ratios=ratios, depths=depths, kernel_size=kernel,
        rms_norm_eps=float(legacy.get("layernorm_eps", 1e-5)),
        layer_scale_init_value=float(legacy.get("layer_scale_init_value", 1e-6)),
        initializer_range=float(legacy.get("weight_init_value", 1e-2)),
        vae_std=float(legacy.get("fix_std", 0.5)) / 0.8,
    )


class LegacyVibeVoiceConfig(PreTrainedConfig):
    model_type = "vibevoice"
    is_composition = True

    def __init__(
        self, acoustic_tokenizer_config=None, semantic_tokenizer_config=None,
        decoder_config=None, text_config=None, **kwargs,
    ):
        acoustic = copy.deepcopy(acoustic_tokenizer_config or {})
        semantic = copy.deepcopy(semantic_tokenizer_config or {"vae_dim": 128, "fix_std": 0.0})
        text = copy.deepcopy(decoder_config or text_config or {})
        # Transformers 5 normalizes the old Qwen2 rope fields internally.
        text.pop("model_type", None)
        self.text_config = Qwen2Config(**text)
        self.decoder_config = self.text_config
        self.acoustic_tokenizer_config = acoustic
        self.semantic_tokenizer_config = semantic
        self.acoustic_encoder_config = encoder_config(acoustic)
        self.semantic_encoder_config = encoder_config(semantic)
        self.speech_tok_compress_ratio = int(kwargs.pop("speech_tok_compress_ratio", 3200))
        self.target_sample_rate = int(kwargs.pop("target_sample_rate", 24000))
        self.audio_encoder_chunk_samples = int(kwargs.pop("audio_encoder_chunk_samples", 1440000))
        if self.target_sample_rate != 24000:
            raise ValueError("Original VibeVoice-ASR requires 24 kHz audio")
        if any(math.prod(config.downsampling_ratios) != self.speech_tok_compress_ratio for config in (
            self.acoustic_encoder_config, self.semantic_encoder_config,
        )):
            raise ValueError("VibeVoice encoder stride does not match speech_tok_compress_ratio")
        if self.audio_encoder_chunk_samples <= 0 or self.audio_encoder_chunk_samples % self.speech_tok_compress_ratio:
            raise ValueError("Audio encoder chunk size must be a positive multiple of the encoder stride")
        # Do not let serialized derived fields replace the reconstructed configs.
        kwargs.pop("acoustic_encoder_config", None)
        kwargs.pop("semantic_encoder_config", None)
        super().__init__(**kwargs)

    def get_text_config(self, *args, **kwargs):
        return self.text_config

    def __reduce__(self):
        # vLLM sends this config to spawned engines/workers. Restore their local
        # registries before they use it, without an installed plugin entry point.
        return _restore_config, (self.__dict__,)


def _restore_config(state):
    from . import register

    register()
    config = LegacyVibeVoiceConfig.__new__(LegacyVibeVoiceConfig)
    config.__dict__.update(state)
    return config
