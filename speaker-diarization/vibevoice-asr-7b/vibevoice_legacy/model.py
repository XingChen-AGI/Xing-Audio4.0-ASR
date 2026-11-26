"""Original VibeVoice-ASR multimodal model for the vLLM 0.26 API."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from torch import nn
from transformers import BatchFeature
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import SupportsMultiModal, SupportsPP
from vllm.model_executor.models.utils import AutoWeightsLoader, init_vllm_registered_model, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.parse import MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder, BaseMultiModalProcessor, BaseProcessingInfo,
    PromptReplacement, PromptUpdateDetails,
)

from .audio import AudioEncoder
from .weights import mapped_weights


AUDIO_PLACEHOLDER = "<|AUDIO|>"


class VibeVoiceProcessingInfo(BaseProcessingInfo):
    def get_supported_mm_limits(self):
        return {"audio": 1}

    def get_data_parser(self):
        # In 0.26 this lives on ProcessingInfo; the old plugin's
        # Processor._get_data_parser override is no longer consulted.
        return MultiModalDataParser(target_sr=24000, target_channels=1, audio_resample_method="soxr")

    def max_audio_samples(self, seq_len):
        config = self.get_hf_config()
        return min(61 * 60 * 24000, max(1, seq_len - 3) * config.speech_tok_compress_ratio)

    def get_mm_max_tokens_per_item(self, seq_len, mm_counts):
        if not mm_counts.get("audio", 0):
            return {}
        ratio = self.get_hf_config().speech_tok_compress_ratio
        return {"audio": min(seq_len, (self.max_audio_samples(seq_len) + ratio - 1) // ratio + 3)}


class VibeVoiceDummyInputsBuilder(BaseDummyInputsBuilder[VibeVoiceProcessingInfo]):
    def get_dummy_text(self, mm_counts):
        return AUDIO_PLACEHOLDER * mm_counts.get("audio", 0)

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options):
        return {"audio": self._get_dummy_audios(
            length=self.info.max_audio_samples(seq_len),
            num_audios=mm_counts.get("audio", 0), overrides=mm_options.get("audio"),
        )}


class VibeVoiceMultiModalProcessor(BaseMultiModalProcessor[VibeVoiceProcessingInfo]):
    def _call_hf_processor(self, prompt, mm_data, mm_kwargs, tok_kwargs):
        # No Whisper/Qwen2AudioProcessor or AutoProcessor registration is needed:
        # this model's two causal VAEs consume raw 24 kHz waveforms on the GPU.
        tokenizer = self.info.get_tokenizer()
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        audios = mm_data.get("audios", mm_data.get("audio", []))
        if isinstance(audios, tuple):
            audios = [audios]
        if isinstance(audios, np.ndarray) and audios.ndim == 1:
            audios = [audios]
        result = {"input_ids": [ids]}
        if audios is not None and len(audios):
            waveforms = []
            for audio in audios:
                source_rate = 24000
                if isinstance(audio, tuple):
                    audio, source_rate = audio
                audio = np.asarray(audio, dtype=np.float32)
                if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
                    raise ValueError("VibeVoice requires finite, non-empty mono audio")
                if source_rate != 24000:
                    from vibevoice_infer.audio_io import resample_audio

                    audio = resample_audio(audio, source_rate=source_rate, target_rate=24000)
                waveforms.append(torch.from_numpy(np.ascontiguousarray(audio)))
            result["input_values"] = nn.utils.rnn.pad_sequence(waveforms, batch_first=True)
            result["audio_lengths"] = torch.tensor([len(waveform) for waveform in waveforms], dtype=torch.long)
        return BatchFeature(result, tensor_type="pt")

    def _hf_processor_applies_updates(self, prompt_text, mm_items, hf_processor_mm_kwargs, tokenization_kwargs):
        return False

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        return {name: MultiModalFieldConfig.batched("audio")
                for name in ("input_values", "audio_lengths") if name in hf_inputs}

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        lengths = out_mm_kwargs.get_data().get("audio_lengths", [])
        if isinstance(lengths, torch.Tensor):
            lengths = lengths.reshape(-1).tolist()
        ratio = self.info.get_hf_config().speech_tok_compress_ratio
        tokenizer = self.info.get_tokenizer()
        start_id, pad_id, end_id = [tokenizer.convert_tokens_to_ids(token) for token in (
            "<|object_ref_start|>", "<|box_start|>", "<|object_ref_end|>",
        )]

        def replacement(item_idx):
            samples = int(lengths[item_idx])
            if samples <= 0:
                raise ValueError("VibeVoice requires a non-empty waveform")
            features = (samples + ratio - 1) // ratio
            return PromptUpdateDetails.select_token_id(
                [start_id] + [pad_id] * features + [end_id, 198], embed_token_id=pad_id,
            )

        return [PromptReplacement(modality="audio", target=AUDIO_PLACEHOLDER, replacement=replacement)]


@MULTIMODAL_REGISTRY.register_processor(
    VibeVoiceMultiModalProcessor,
    info=VibeVoiceProcessingInfo,
    dummy_inputs=VibeVoiceDummyInputsBuilder,
)
class VibeVoiceForASRTraining(nn.Module, SupportsMultiModal, SupportsPP):
    @classmethod
    def get_placeholder_str(cls, modality, i):
        return AUDIO_PLACEHOLDER if modality.startswith("audio") else None

    def __init__(self, *, vllm_config: VllmConfig, prefix=""):
        super().__init__()
        self.config = vllm_config.model_config.hf_config
        self.dtype = vllm_config.model_config.dtype
        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_encoder = AudioEncoder(self.config)
        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config, hf_config=self.config.get_text_config(),
                prefix=maybe_prefix(prefix, "language_model"), architectures=["Qwen2ForCausalLM"],
            )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    def embed_multimodal(self, **kwargs):
        values = kwargs.get("input_values")
        lengths = kwargs.get("audio_lengths")
        if values is None:
            return []
        if lengths is None:
            raise ValueError("VibeVoice audio lengths are missing")
        if isinstance(values, torch.Tensor):
            waveforms = [values] if values.ndim == 1 else list(values)
        else:
            waveforms = list(values)
        if isinstance(lengths, torch.Tensor):
            lengths = lengths.reshape(-1).tolist()
        else:
            lengths = [int(length) for length in lengths]
        if len(waveforms) != len(lengths):
            raise ValueError("VibeVoice requires one sample count per waveform")
        embeddings = []
        for waveform, samples in zip(waveforms, lengths):
            waveform = waveform.reshape(-1)
            if not 0 < samples <= waveform.numel():
                raise ValueError("Invalid VibeVoice audio length")
            embedding = self.audio_encoder(waveform[:samples])
            expected = (samples + self.config.speech_tok_compress_ratio - 1) // self.config.speech_tok_compress_ratio
            if embedding.shape[0] != expected:
                raise RuntimeError(f"VibeVoice produced {embedding.shape[0]} frames, expected {expected}")
            embeddings.append(embedding.to(dtype=self.dtype))
        return embeddings

    # SupportsMultiModal supplies vLLM 0.26's embed_input_ids implementation,
    # which merges embeddings using the is_multimodal mask and marked LM.

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids=input_ids, positions=positions,
            intermediate_tensors=intermediate_tensors, inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states):
        return self.language_model.compute_logits(hidden_states)

    def load_weights(self, weights):
        return AutoWeightsLoader(self).load_weights(mapped_weights(weights))
