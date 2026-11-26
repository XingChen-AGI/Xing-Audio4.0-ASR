"""Generation configuration recovery for MOSS fine-tuned checkpoints."""

from __future__ import annotations

import copy
import logging
from typing import Any


LOG = logging.getLogger(__name__)
MOSS_BOS_TOKEN_ID = 151643
MOSS_EOS_TOKEN_ID = 151645
MOSS_PAD_TOKEN_ID = 151643


def moss_generation_config(model: Any, processor: Any) -> Any:
    """Restore the original MOSS special-token settings on a config copy."""
    for token, expected in (
        ("<|endoftext|>", MOSS_PAD_TOKEN_ID),
        ("<|im_end|>", MOSS_EOS_TOKEN_ID),
    ):
        actual = processor.tokenizer.convert_tokens_to_ids(token)
        if actual != expected:
            raise ValueError(
                f"MOSS tokenizer mismatch: {token} maps to {actual}, expected {expected}."
            )
    config = copy.deepcopy(model.generation_config)
    for field, expected in (
        ("bos_token_id", MOSS_BOS_TOKEN_ID),
        ("eos_token_id", MOSS_EOS_TOKEN_ID),
        ("pad_token_id", MOSS_PAD_TOKEN_ID),
    ):
        previous = getattr(config, field, None)
        if previous != expected:
            LOG.warning("Restoring original MOSS %s: %s -> %d", field, previous, expected)
        setattr(config, field, expected)
    # Prevent legacy regeneration from model.config, which may lack text EOS.
    config._from_model_config = False
    return config
