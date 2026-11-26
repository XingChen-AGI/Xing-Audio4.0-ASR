"""Runtime registration of the original Microsoft VibeVoice-ASR checkpoint."""

from __future__ import annotations

import os
from importlib.metadata import entry_points


def configure_plugins():
    """Disable the incompatible old plugin, keeping other selected plugins."""
    configured = os.environ.get("VLLM_PLUGINS")
    names = ([entry.name for entry in entry_points(group="vllm.general_plugins")]
             if configured is None else configured.split(","))
    names = [name.strip() for name in names
             if name.strip() not in ("", "vibevoice", "vibevoice_legacy_asr")]
    os.environ["VLLM_PLUGINS"] = ",".join(dict.fromkeys(names))


def register():
    """Register explicitly in the launcher and when a worker restores config."""
    from transformers import AutoConfig, AutoTokenizer, Qwen2Tokenizer
    from vllm.model_executor.models import ModelRegistry

    from .configuration import LegacyVibeVoiceConfig

    AutoConfig.register("vibevoice", LegacyVibeVoiceConfig, exist_ok=True)
    AutoTokenizer.register(
        LegacyVibeVoiceConfig, fast_tokenizer_class=Qwen2Tokenizer, exist_ok=True,
    )
    for architecture in ("VibeVoice", "VibeVoiceForASRTraining"):
        ModelRegistry.register_model(
            architecture, "vibevoice_legacy.model:VibeVoiceForASRTraining",
        )
