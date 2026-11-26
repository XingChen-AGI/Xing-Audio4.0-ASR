#!/usr/bin/env python3
"""Prepare the original VibeVoice-ASR tokenizer with Transformers 5 only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


TOKENS = {
    "<|object_ref_start|>": 151646, "<|object_ref_end|>": 151647,
    "<|box_start|>": 151648, "<|AUDIO|>": 151665,
    "<|audio_bos|>": 151666, "<|audio_eos|>": 151667,
}


def prepare(output: Path, *, base_tokenizer="Qwen/Qwen2.5-7B", revision="main", config_only=False):
    from transformers import AutoTokenizer, __version__

    output = output.expanduser()
    config_path = output / "config.json"
    config = {"model_type": "qwen2"}
    if config_only:
        if not (output / "tokenizer_config.json").is_file():
            raise FileNotFoundError(f"Existing tokenizer files are required for --config-only: {output}")
        if config_path.exists():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config.get("model_type") != "qwen2":
                raise ValueError(f"Refusing to overwrite a model config: {config_path}. Use a separate tokenizer directory.")
        tokenizer = AutoTokenizer.from_pretrained(output, local_files_only=True)
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Tokenizer output must be an empty directory: {output}; use --config-only to repair existing files")
        tokenizer = AutoTokenizer.from_pretrained(base_tokenizer, revision=revision)
    for token, expected in TOKENS.items():
        if not config_only and token in ("<|AUDIO|>", "<|audio_bos|>", "<|audio_eos|>"):
            tokenizer.add_tokens([token], special_tokens=True)
        if tokenizer.encode(token, add_special_tokens=False) != [expected]:
            source = output if config_only else base_tokenizer
            raise ValueError(f"Tokenizer {source!r} does not have the original ASR ID {expected} for {token}")
    if tokenizer.encode("\n", add_special_tokens=False) != [198]:
        raise ValueError("Expected the Qwen newline token 198")
    if not config_only:
        tokenizer.save_pretrained(output)
    if not config_path.exists() or "transformers_version" not in config:
        # vLLM also calls AutoConfig on the tokenizer directory. This is only
        # tokenizer type metadata; the actual decoder config comes from --model.
        # TF5 can mistake versionless local configs for an old Mistral tokenizer.
        config.setdefault("transformers_version", __version__)
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-tokenizer", default="Qwen/Qwen2.5-7B", help="Base tokenizer ID or local path; no model weights are loaded.")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--config-only", action="store_true", help="Repair an existing tokenizer directory offline by adding config.json; preserve tokenizer files.")
    args = parser.parse_args()
    print(f"Prepared tokenizer: {prepare(args.output, base_tokenizer=args.base_tokenizer, revision=args.revision, config_only=args.config_only)}")


if __name__ == "__main__":
    main()
