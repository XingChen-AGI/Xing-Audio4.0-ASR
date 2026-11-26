"""Original VibeVoice causal audio encoding using Transformers 5 encoder layers."""

from __future__ import annotations

import os

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.vibevoice_acoustic_tokenizer.modeling_vibevoice_acoustic_tokenizer import (
    VibeVoiceAcousticTokenizerCausalConv1d,
    VibeVoiceAcousticTokenizerConv1dPaddingCache,
    VibeVoiceAcousticTokenizerEncoderModel,
)


class LegacyCausalConv1d(nn.Module):
    """Keep the original per-layer right padding, including sub-stride tails.

    Transformers' converted encoder expects an already padded waveform. The
    original weights' encoder instead rounds up at each strided convolution.
    Padding only the waveform changes the last frame after intervening biases
    and nonlinearities. Reuse the layers with their original padding behavior.
    """

    def __init__(self, layer):
        super().__init__()
        self.conv = layer.conv
        self.left_pad = layer.left_pad
        self.in_channels = layer.in_channels
        self.cache_key = layer.cache_key

    def forward(self, hidden_states, padding_cache=None):
        samples = hidden_states.shape[-1]
        stride = self.conv.stride[0]
        if padding_cache is None:
            hidden_states = F.pad(hidden_states, (self.left_pad, 0))
        else:
            hidden_states = padding_cache.update(hidden_states, self.cache_key, self)
        if padding_cache is None or padding_cache.is_final:
            hidden_states = F.pad(hidden_states, (0, (-samples) % stride))
        return self.conv(hidden_states)


def _legacy_padding(module):
    for name, child in list(module.named_children()):
        if isinstance(child, VibeVoiceAcousticTokenizerCausalConv1d):
            setattr(module, name, LegacyCausalConv1d(child))
        else:
            _legacy_padding(child)


class RMSNorm(nn.Module):
    def __init__(self, size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, inputs):
        values = inputs.float()
        values = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return values.to(inputs.dtype) * self.weight


class Connector(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, output_size)
        self.norm = RMSNorm(output_size)
        self.fc2 = nn.Linear(output_size, output_size)

    def forward(self, inputs):
        return self.fc2(self.norm(self.fc1(inputs)))


class AudioEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.acoustic_encoder = VibeVoiceAcousticTokenizerEncoderModel(config.acoustic_encoder_config)
        self.semantic_encoder = VibeVoiceAcousticTokenizerEncoderModel(config.semantic_encoder_config)
        self.acoustic_connector = Connector(config.acoustic_encoder_config.hidden_size, config.text_config.hidden_size)
        self.semantic_connector = Connector(config.semantic_encoder_config.hidden_size, config.text_config.hidden_size)
        _legacy_padding(self)
        # vLLM creates the rest of the model in its LM dtype. The original VAE
        # and connectors must stay float32, as in Microsoft's ASR plugin.
        self.float()

    @torch.inference_mode()
    def forward(self, waveform):
        waveform = waveform.reshape(1, 1, -1).to(device=next(self.parameters()).device, dtype=torch.float32)
        acoustic_cache = VibeVoiceAcousticTokenizerConv1dPaddingCache()
        semantic_cache = VibeVoiceAcousticTokenizerConv1dPaddingCache()
        acoustic, semantic = [], []
        chunk_size = self.config.audio_encoder_chunk_samples
        for start in range(0, waveform.shape[-1], chunk_size):
            chunk = waveform[..., start:start + chunk_size]
            is_final = start + chunk_size >= waveform.shape[-1]
            acoustic_cache.is_final = semantic_cache.is_final = is_final
            acoustic.append(self.acoustic_encoder(chunk, padding_cache=acoustic_cache).latents)
            semantic.append(self.semantic_encoder(chunk, padding_cache=semantic_cache).latents)
        acoustic = torch.cat(acoustic, dim=1)
        semantic = torch.cat(semantic, dim=1)
        original = self.config.acoustic_tokenizer_config
        distribution = original.get("std_dist_type", "gaussian")
        use_mean = os.environ.get("VIBEVOICE_USE_MEAN", "").strip().lower() in ("1", "true", "yes")
        if not use_mean:
            std = float(original.get("fix_std", 0.5))
            if distribution == "gaussian":
                std = torch.randn(acoustic.shape[0], device=acoustic.device, dtype=acoustic.dtype) * (std / 0.8)
                acoustic = acoustic + std[:, None, None] * torch.randn_like(acoustic)
            elif distribution == "fix":
                acoustic = acoustic + std * torch.randn_like(acoustic)
            elif distribution != "none":
                raise ValueError(f"Unsupported original acoustic token distribution: {distribution}")
        return (self.acoustic_connector(acoustic) + self.semantic_connector(semantic)).squeeze(0)


class AudioNormalizer:
    """Match the original -25 dBFS normalization and clipping prevention."""

    def __call__(self, audio):
        import numpy as np

        normalized = audio * (10 ** (-25 / 20) / (np.sqrt(np.mean(audio ** 2)) + 1e-6))
        peak = np.max(np.abs(normalized))
        return normalized / (peak + 1e-6 if peak > 1.0 else 1.0)
