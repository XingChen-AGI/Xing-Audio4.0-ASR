"""Prompt length helper extracted for MOSS benchmark inference."""

def expanded_prompt_length(processor, inputs):
    """Count the exact native audio span, including its numeric time markers.

    Swift passes placeholder IDs to set_default_max_tokens; vLLM replaces
    them later. Count from the already resampled waveform without running
    the feature extractor or the Whisper encoder a second time.
    """
    audios = inputs.get("audios") or []
    if len(audios) != 1:
        raise ValueError("MOSS vLLM requires exactly one decoded audio")
    waveform, sampling_rate = audios[0]
    extractor = processor.feature_extractor
    if int(sampling_rate) != int(extractor.sampling_rate):
        raise ValueError("MOSS vLLM audio must be resampled to the processor sampling rate")
    if getattr(waveform, "ndim", 1) != 1 or len(waveform) == 0:
        raise ValueError("MOSS vLLM requires a non-empty mono waveform")
    chunk_samples = int(extractor.n_samples)
    stride = int(extractor.hop_length) * 2 * int(processor.audio_merge_size)
    if min(chunk_samples, stride) <= 0:
        raise ValueError("Invalid MOSS processor audio stride/chunk size")
    token_count = sum(
        (min(chunk_samples, len(waveform) - start) - 1) // stride + 1
        for start in range(0, len(waveform), chunk_samples)
    )
    input_ids = inputs["input_ids"]
    if hasattr(input_ids, "tolist"):
        input_ids = input_ids.tolist()
    if input_ids.count(int(processor.audio_token_id)) != 1:
        raise ValueError("Expected one unexpanded MOSS audio placeholder in vLLM prompt")
    # The surrounding audio_start/audio_end tokens are already in input_ids.
    return len(input_ids) - 1 + len(processor._audio_span_ids(token_count))
