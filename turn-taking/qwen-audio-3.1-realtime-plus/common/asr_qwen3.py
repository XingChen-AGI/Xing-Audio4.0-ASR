#!/usr/bin/env python3
"""Qwen3-ASR + Qwen3-ForcedAligner transcription for turn-taking evaluation.

Produces one JSON file per sample:
    {
      "text": "word1 word2 ...",
      "chunks": [{"text": "word1", "timestamp": [start, end]}, ...]
    }

The script is intended to run in a Qwen3-ASR environment configured through
config.asr.python_exe. Language must be provided explicitly because Qwen3-ASR
does not support automatic language detection.

Usage:
    /path/to/venv/qwen3asr/bin/python common/asr_qwen3.py \
        --config config/smart_turn_v2.yaml \
        --root-dir results/qwen_audio_realtime_v2/ez_zh/complete \
        --lang zh
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_common import load_config, project_root_from_config


def _iter_sample_dirs(root_dir: str):
    """Yield sample directories under root_dir."""
    for name in sorted(os.listdir(root_dir)):
        path = os.path.join(root_dir, name)
        if os.path.isdir(path):
            yield name, path


def _lang_name(lang: str) -> str:
    """Map a short language code to the Qwen3-ASR language name."""
    return "Chinese" if lang == "zh" else "English"


def _transcribe_aligned(asr_model, aligner, wav_path: str, lang_name: str) -> list:
    """Transcribe and align audio; return word-level chunks.

    Falls back to a single chunk covering the full audio if alignment fails.
    """
    results = asr_model.transcribe(audio=wav_path, language=lang_name)
    text = results[0].text.strip() if results else ""

    if not text:
        return []

    import wave as _wave

    with _wave.open(wav_path, "rb") as w:
        dur = w.getnframes() / float(w.getframerate())

    chunks = []
    try:
        aligned = aligner.align(audio=wav_path, text=text, language=lang_name)
        word_results = aligned[0].items if aligned else None
        if word_results:
            for wr in word_results:
                chunks.append({
                    "text": wr.text,
                    "timestamp": [float(wr.start_time), float(wr.end_time)],
                })
    except Exception as e:
        print(f"  [aligner] fallback to single chunk: {e}", file=sys.stderr)

    if not chunks:
        chunks = [{"text": text, "timestamp": [0.0, dur]}]
    return chunks


def run(args):
    cfg = load_config(args.config)
    asr_cfg = cfg["asr"]
    root = project_root_from_config(args.config)
    root_dir = os.path.join(root, args.root_dir) if not os.path.isabs(args.root_dir) else args.root_dir

    audio_name = args.audio_name
    json_name = audio_name.rsplit(".", 1)[0] + ".json"
    lang_name = _lang_name(args.lang)

    import torch
    from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner

    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    print(f"[asr_qwen3] loading ASR={asr_cfg['asr_model']}")
    asr_model = Qwen3ASRModel.from_pretrained(
        asr_cfg["asr_model"],
        dtype=torch.bfloat16,
        max_new_tokens=4096,
        device_map=device,
    )
    print(f"[asr_qwen3] loading Aligner={asr_cfg['aligner_model']}")
    aligner = Qwen3ForcedAligner.from_pretrained(
        asr_cfg["aligner_model"],
        dtype=torch.bfloat16,
        device_map=device,
    )

    total = done = skipped = failed = 0
    for name, sdir in _iter_sample_dirs(root_dir):
        audio_path = os.path.join(sdir, audio_name)
        if not os.path.exists(audio_path):
            continue
        total += 1
        json_path = os.path.join(sdir, json_name)
        if os.path.exists(json_path) and not args.overwrite:
            skipped += 1
            continue

        try:
            chunks = _transcribe_aligned(asr_model, aligner, audio_path, lang_name)
            out = {
                "text": " ".join(c["text"] for c in chunks).strip(),
                "chunks": chunks,
            }
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=4, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            done += 1
            print(f"[{name}] ok: {len(chunks)} words, {out['text'][:60]!r}")
        except Exception as e:
            failed += 1
            print(f"[{name}] FAIL: {type(e).__name__}: {e}", file=sys.stderr)

    print(f"[asr_qwen3] done: {done}/{total} (skip={skipped} fail={failed})")
    if failed:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--root-dir", required=True, help="directory containing sample subdirectories")
    parser.add_argument("--lang", default="en", choices=["en", "zh"],
                        help="dataset language: en or zh (Qwen3-ASR requires explicit language)")
    parser.add_argument("--audio-name", default="output.wav",
                        help="audio filename to transcribe")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
