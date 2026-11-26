"""Rank assignment and isolation of independent vLLM replicas."""

from __future__ import annotations

import os
from contextlib import contextmanager

from .data_types import DistributedContext


def initialize_distributed() -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size < 1:
        raise ValueError(f"WORLD_SIZE must be positive, got {world_size}.")
    if not 0 <= rank < world_size:
        raise ValueError(f"RANK must be in [0, {world_size}), got {rank}.")
    if local_rank < 0:
        raise ValueError(f"LOCAL_RANK must be non-negative, got {local_rank}.")
    return DistributedContext(rank=rank, world_size=world_size, local_rank=local_rank)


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
