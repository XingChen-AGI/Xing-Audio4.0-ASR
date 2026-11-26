#!/usr/bin/env python3
"""Backfill input.wav for existing inference output directories.

Some early inference runs saved output.wav and events.jsonl but not input audio.
This utility enumerates samples with the same dataset logic as the inference
scripts and writes input.wav from the source WAV. If input.pcm exists, it adds
a RIFF header, verifies the bytes, and removes the PCM file.

No model/API calls are made.

Usage:
    python common/backfill_input_wav.py \
        --config config/smart_turn_v2.yaml \
        --infer-root results/qwen_audio_realtime_v2 \
        --dry-run

    python common/backfill_input_wav.py \
        --config config/smart_turn_v2.yaml \
        --infer-root results/qwen_audio_realtime_v2
"""

import argparse
import json
import os
import sys
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from infer_common import (
    iter_ez_samples,
    iter_label_samples,
    load_config,
    load_input_pcm,
    project_root_from_config,
    write_pcm16_wav,
)


def _read_meta(out_dir: str) -> dict:
    path = os.path.join(out_dir, "infer_meta.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _verify_wav_matches(wav_path: str, pcm: bytes, sample_rate: int) -> bool:
    """Read back the WAV and verify rate, channels, and frames."""
    try:
        with wave.open(wav_path, "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                return False
            if wf.getframerate() != sample_rate:
                return False
            if wf.getnframes() * 2 != len(pcm):
                return False
            return wf.readframes(wf.getnframes()) == pcm
    except Exception:
        return False


def _enumerate_samples(root: str, ds: dict, task: str):
    """Enumerate samples exactly like the inference scripts."""
    if ds.get("label"):
        return iter_label_samples(os.path.join(root, ds["path"]), ds["label"], task)
    task_dir = os.path.join(root, ds["path"], ds["tasks"][task])
    if not os.path.isdir(task_dir):
        return []
    return iter_ez_samples(task_dir, task)


def backfill_task(root: str, cfg_model: dict, task_out: str, samples,
                  default_input_rate: int, overwrite: bool, keep_pcm: bool,
                  dry_run: bool, stats: dict):
    sample_map = dict(samples)
    try:
        entries = sorted(e for e in os.listdir(task_out)
                         if os.path.isdir(os.path.join(task_out, e)))
    except FileNotFoundError:
        return

    for i, uttid in enumerate(entries, 1):
        out_dir = os.path.join(task_out, uttid)
        wav_path = os.path.join(out_dir, "input.wav")
        pcm_path = os.path.join(out_dir, "input.pcm")
        meta = _read_meta(out_dir)
        input_rate = meta.get("input_rate") or default_input_rate
        if not input_rate:
            stats["skipped_no_rate"] += 1
            print(f"[backfill] WARN: {out_dir}: no input_rate, skipped")
            continue

        has_pcm = os.path.exists(pcm_path)
        wav_exists = os.path.exists(wav_path)

        if wav_exists and not overwrite and not has_pcm:
            stats["skipped_existing"] += 1
            continue

        if dry_run:
            if has_pcm:
                stats["would_from_pcm"] += 1
            elif uttid in sample_map:
                stats["would_from_source"] += 1
            else:
                stats["unmapped"] += 1
            continue

        if has_pcm:
            with open(pcm_path, "rb") as f:
                pcm = f.read()
            if not pcm:
                stats["errors"] += 1
                print(f"[backfill] ERROR: {pcm_path}: empty file")
                continue
            dur = len(pcm) / 2 / input_rate
            meta_dur = meta.get("duration_in")
            if meta_dur is not None and abs(dur - meta_dur) > 0.05:
                stats["duration_mismatch"] += 1
                print(f"[backfill] WARN: {out_dir}: pcm duration {dur:.3f}s "
                      f"!= meta {meta_dur:.3f}s")

            if overwrite or not wav_exists:
                write_pcm16_wav(wav_path, pcm, input_rate)
                stats["written_from_pcm"] += 1
            if not _verify_wav_matches(wav_path, pcm, input_rate):
                stats["errors"] += 1
                print(f"[backfill] ERROR: {out_dir}: input.wav verification failed; "
                      f"keeping input.pcm")
                continue
            if not keep_pcm:
                os.remove(pcm_path)
                stats["deleted_pcm"] += 1
        else:
            src = sample_map.get(uttid)
            if src is None:
                stats["unmapped"] += 1
                print(f"[backfill] WARN: {out_dir}: source wav not found, skipped")
                continue
            pcm, dur = load_input_pcm(src, input_rate)
            meta_dur = meta.get("duration_in")
            if meta_dur is not None and abs(dur - meta_dur) > 0.05:
                stats["duration_mismatch"] += 1
                print(f"[backfill] WARN: {out_dir}: source duration {dur:.3f}s "
                      f"!= meta {meta_dur:.3f}s")
            write_pcm16_wav(wav_path, pcm, input_rate)
            stats["written_from_source"] += 1

        if i % 500 == 0:
            print(f"[backfill]   {i}/{len(entries)} ...")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to config.yaml")
    parser.add_argument("--infer-root", default=None,
                        help="inference root, e.g. results/qwen_audio_realtime")
    parser.add_argument("--model-key", default=None,
                        help="comma-separated model keys")
    parser.add_argument("--dataset", default=None, help="dataset key filter")
    parser.add_argument("--task", default=None, help="task filter")
    parser.add_argument("--overwrite", action="store_true",
                        help="overwrite existing input.wav")
    parser.add_argument("--keep-pcm", action="store_true",
                        help="keep input.pcm after verification")
    parser.add_argument("--dry-run", action="store_true",
                        help="count actions without writing or deleting")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = project_root_from_config(args.config)
    infer_root = args.infer_root or os.path.join(root, cfg["runtime"]["results_root"])
    infer_root = os.path.abspath(infer_root)
    if not os.path.isdir(infer_root):
        raise SystemExit(f"infer root not found: {infer_root}")

    if args.model_key:
        model_keys = [k.strip() for k in args.model_key.split(",") if k.strip()]
    else:
        model_keys = [k for k in cfg["models"]
                      if os.path.isdir(os.path.join(infer_root, k))]
    if not model_keys:
        raise SystemExit(f"no model dirs under {infer_root}")

    stats = {
        "written_from_source": 0,
        "written_from_pcm": 0,
        "skipped_existing": 0,
        "skipped_no_rate": 0,
        "would_from_source": 0,
        "would_from_pcm": 0,
        "unmapped": 0,
        "duration_mismatch": 0,
        "deleted_pcm": 0,
        "errors": 0,
    }

    print(f"[backfill] config={args.config}")
    print(f"[backfill] infer_root={infer_root}")
    print(f"[backfill] models={model_keys} dry_run={args.dry_run} "
          f"overwrite={args.overwrite} keep_pcm={args.keep_pcm}")

    for model_key in model_keys:
        cfg_model = cfg["models"].get(model_key)
        if not cfg_model:
            print(f"[backfill] WARN: config.models.{model_key} not found, skipped")
            continue
        default_input_rate = cfg_model.get("input_rate")
        if not default_input_rate:
            print(f"[backfill] WARN: models.{model_key} has no input_rate, skipped")
            continue
        model_root = os.path.join(infer_root, model_key)
        if not os.path.isdir(model_root):
            continue

        for ds_name, ds in cfg["datasets"].items():
            if args.dataset and ds_name != args.dataset:
                continue
            ds_root = os.path.join(model_root, ds_name)
            if not os.path.isdir(ds_root):
                continue
            for task in ds["tasks"]:
                if args.task and task != args.task:
                    continue
                task_out = os.path.join(ds_root, task)
                if not os.path.isdir(task_out):
                    continue
                samples = _enumerate_samples(root, ds, task)
                print(f"[backfill] {model_key}/{ds_name}/{task}: "
                      f"dirs={len(os.listdir(task_out))} enum={len(samples)}")
                backfill_task(root, cfg_model, task_out, samples,
                              default_input_rate, args.overwrite, args.keep_pcm,
                              args.dry_run, stats)

    print("[backfill] done")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
