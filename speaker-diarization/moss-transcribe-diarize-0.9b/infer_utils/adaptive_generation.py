"""Per-sequence output limits for batched Transformers generation.

The inference entry points install this wrapper after loading a model.  It
keeps the user-provided ``max_new_tokens`` value as a hard ceiling while
deriving a smaller limit for every batch row from its unpadded prompt length.
"""

from __future__ import annotations

import copy
import logging
import types
from collections.abc import Sequence
from typing import Any

import torch


DEFAULT_MAX_NEW_TOKEN_OFFSET = 200


def resolve_max_new_token_limits(
    input_lengths: Sequence[int],
    *,
    hard_limit: int,
    offset: int = DEFAULT_MAX_NEW_TOKEN_OFFSET,
    context_limit: int | None = None,
) -> tuple[int, ...]:
    """Resolve output budgets and optionally keep prompt + output in context."""

    hard_limit = int(hard_limit)
    offset = int(offset)
    if hard_limit <= 0:
        raise ValueError("hard_limit must be positive.")
    if offset < 0:
        raise ValueError("offset must be non-negative.")
    if context_limit is not None and int(context_limit) <= 0:
        raise ValueError("context_limit must be positive when provided.")
    if not input_lengths:
        raise ValueError("input_lengths must not be empty.")

    normalised_lengths = tuple(int(length) for length in input_lengths)
    if any(length <= 0 for length in normalised_lengths):
        raise ValueError("Every input sequence length must be positive.")
    limits = []
    for input_length in normalised_lengths:
        limit = min(hard_limit, input_length + offset)
        if context_limit is not None:
            remaining = int(context_limit) - input_length
            if remaining <= 0:
                raise ValueError(
                    f"Input length {input_length} leaves no generation room in "
                    f"context_limit={int(context_limit)}."
                )
            limit = min(limit, remaining)
        limits.append(limit)
    return tuple(limits)


class PerSequenceMaxNewTokensCriteria:
    """Stop individual batch rows after their own generated-token limit."""

    def __init__(self, *, prompt_width: int, limits: Sequence[int]) -> None:
        self.prompt_width = int(prompt_width)
        self.limits = tuple(int(limit) for limit in limits)
        # Transformers masks already-finished rows to pad tokens only when at
        # least one stopping criterion exposes this marker. Both target models
        # configure pad/EOS tokens; the marker also keeps that masking active
        # when their EOS criterion is customized or removed.
        self.eos_token_id: tuple[int, ...] = ()
        self._limit_cache: dict[tuple[torch.device, int], torch.Tensor] = {}
        if self.prompt_width <= 0:
            raise ValueError("prompt_width must be positive.")
        if not self.limits or any(limit <= 0 for limit in self.limits):
            raise ValueError("Every per-sequence generation limit must be positive.")

    def _expanded_limits(self, batch_size: int, device: torch.device) -> torch.Tensor:
        cache_key = (device, int(batch_size))
        cached = self._limit_cache.get(cache_key)
        if cached is not None:
            return cached
        source_batch_size = len(self.limits)
        if batch_size % source_batch_size != 0:
            raise RuntimeError(
                "Generation expanded the batch to an incompatible size: "
                f"source={source_batch_size}, current={batch_size}."
            )
        expansion = batch_size // source_batch_size
        expanded = torch.tensor(
            self.limits, dtype=torch.long, device=device
        ).repeat_interleave(expansion)
        self._limit_cache[cache_key] = expanded
        return expanded

    def __call__(
        self,
        input_ids: torch.Tensor,
        scores: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.BoolTensor:
        del scores, kwargs
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
            raise RuntimeError(
                "Per-sequence output limiting requires two-dimensional input_ids."
            )
        generated_tokens = max(int(input_ids.shape[1]) - self.prompt_width, 0)
        limits = self._expanded_limits(int(input_ids.shape[0]), input_ids.device)
        return limits <= generated_tokens


def _sequence_lengths(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[int, tuple[int, ...]]:
    input_ids = kwargs.get("input_ids", kwargs.get("inputs"))
    if input_ids is None and args:
        input_ids = args[0]
    attention_mask = kwargs.get("attention_mask")

    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
            raise RuntimeError(
                "Adaptive output limiting requires a two-dimensional attention_mask."
            )
        prompt_width = int(attention_mask.shape[1])
        length_values = (
            attention_mask.sum(dim=1, dtype=torch.long).detach().cpu().tolist()
        )
        input_lengths = tuple(int(length) for length in length_values)
        if input_ids is not None and (
            not isinstance(input_ids, torch.Tensor)
            or input_ids.ndim != 2
            or tuple(input_ids.shape) != tuple(attention_mask.shape)
        ):
            raise RuntimeError(
                "Adaptive output limiting requires input_ids and attention_mask "
                "to have identical two-dimensional shapes."
            )
    else:
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
            raise RuntimeError(
                "Adaptive output limiting requires generate() to receive "
                "two-dimensional input_ids."
            )
        prompt_width = int(input_ids.shape[1])
        input_lengths = (prompt_width,) * int(input_ids.shape[0])

    if prompt_width <= 0 or any(
        length <= 0 or length > prompt_width for length in input_lengths
    ):
        raise RuntimeError(
            f"Invalid input sequence lengths {input_lengths} for width={prompt_width}."
        )
    return prompt_width, input_lengths


def _configured_max_new_tokens(kwargs: dict[str, Any]) -> int | None:
    value = kwargs.get("max_new_tokens")
    if value is None:
        generation_config = kwargs.get("generation_config")
        if isinstance(generation_config, dict):
            value = generation_config.get("max_new_tokens")
        else:
            value = getattr(generation_config, "max_new_tokens", None)
    if value is None:
        return None
    value = int(value)
    return value if value > 0 else None


def _with_max_new_tokens(kwargs: dict[str, Any], value: int) -> dict[str, Any]:
    updated_kwargs = dict(kwargs)
    if "max_new_tokens" in updated_kwargs:
        updated_kwargs["max_new_tokens"] = int(value)
        return updated_kwargs

    generation_config = updated_kwargs.get("generation_config")
    if generation_config is None:
        updated_kwargs["max_new_tokens"] = int(value)
    elif isinstance(generation_config, dict):
        copied_config = copy.deepcopy(generation_config)
        copied_config["max_new_tokens"] = int(value)
        updated_kwargs["generation_config"] = copied_config
    else:
        copied_config = copy.deepcopy(generation_config)
        copied_config.max_new_tokens = int(value)
        updated_kwargs["generation_config"] = copied_config
    return updated_kwargs


def _with_stopping_criterion(
    kwargs: dict[str, Any], criterion: PerSequenceMaxNewTokensCriteria
) -> dict[str, Any]:
    updated_kwargs = dict(kwargs)
    existing = updated_kwargs.get("stopping_criteria")
    if existing is None:
        criteria: list[Any] = []
    else:
        try:
            criteria = list(existing)
        except TypeError as exc:
            raise TypeError(
                "generate(stopping_criteria=...) must be an iterable."
            ) from exc
    criteria.append(criterion)
    updated_kwargs["stopping_criteria"] = criteria
    return updated_kwargs


class AdaptiveMaxNewTokensHandle:
    """A reversible ``generate`` wrapper implementing adaptive row limits."""

    def __init__(
        self,
        model: Any,
        *,
        hard_limit: int,
        offset: int = DEFAULT_MAX_NEW_TOKEN_OFFSET,
        context_limit: int | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        # Reuse the public resolver for configuration validation.
        resolve_max_new_token_limits(
            (1,),
            hard_limit=hard_limit,
            offset=offset,
            context_limit=context_limit,
        )
        self.model = model
        self.hard_limit = int(hard_limit)
        self.offset = int(offset)
        self.context_limit = (
            int(context_limit) if context_limit is not None else None
        )
        self.logger = logger or logging.getLogger(__name__)
        self._had_instance_generate = "generate" in vars(model)
        self._instance_generate = vars(model).get("generate")
        self._original_generate = model.generate
        self._closed = False

    def install(self) -> "AdaptiveMaxNewTokensHandle":
        controller = self

        def wrapped_generate(_model: Any, *args: Any, **kwargs: Any) -> Any:
            prompt_width, input_lengths = _sequence_lengths(args, kwargs)
            configured_limit = _configured_max_new_tokens(kwargs)
            effective_hard_limit = controller.hard_limit
            if configured_limit is not None:
                effective_hard_limit = min(effective_hard_limit, configured_limit)
            limits = resolve_max_new_token_limits(
                input_lengths,
                hard_limit=effective_hard_limit,
                offset=controller.offset,
                context_limit=controller.context_limit,
            )
            updated_kwargs = _with_max_new_tokens(kwargs, max(limits))
            updated_kwargs = _with_stopping_criterion(
                updated_kwargs,
                PerSequenceMaxNewTokensCriteria(
                    prompt_width=prompt_width,
                    limits=limits,
                ),
            )
            controller.logger.debug(
                "adaptive generation input_lengths=%s max_new_tokens=%s "
                "hard_limit=%d offset=%d context_limit=%s",
                input_lengths,
                limits,
                effective_hard_limit,
                controller.offset,
                controller.context_limit,
            )
            return controller._original_generate(*args, **updated_kwargs)

        self.model.generate = types.MethodType(wrapped_generate, self.model)
        self.logger.info(
            "adaptive generation enabled hard_limit=%d input_token_offset=%d "
            "context_limit=%s",
            self.hard_limit,
            self.offset,
            self.context_limit,
        )
        return self

    def close(self) -> None:
        if self._closed:
            return
        if self._had_instance_generate:
            self.model.generate = self._instance_generate
        elif "generate" in vars(self.model):
            delattr(self.model, "generate")
        self._closed = True

    def __enter__(self) -> "AdaptiveMaxNewTokensHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        del exc_type, exc, traceback
        self.close()


def install_adaptive_max_new_tokens(
    model: Any,
    *,
    hard_limit: int,
    offset: int = DEFAULT_MAX_NEW_TOKEN_OFFSET,
    context_limit: int | None = None,
    logger: logging.Logger | None = None,
) -> AdaptiveMaxNewTokensHandle:
    """Install adaptive per-sequence generation limits on ``model``."""

    return AdaptiveMaxNewTokensHandle(
        model,
        hard_limit=hard_limit,
        offset=offset,
        context_limit=context_limit,
        logger=logger,
    ).install()
