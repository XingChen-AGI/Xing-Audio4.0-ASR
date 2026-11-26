#!/usr/bin/env python3
"""Align ground-truth transcript text to input.wav with Qwen3-ForcedAligner.

This script intentionally does NOT run ASR. It reads dataset-side ground-truth
text and writes input_gt.json next to input.wav:

    {"text": "...", "chunks": [{"text": ..., "timestamp": [s, e]}, ...],
     "source": "ground_truth_aligner", "language": "Chinese"}

Run this with the Qwen3-ASR environment / config.asr.python_exe.

Usage:
    /path/to/venv/qwen3asr/bin/python common/align_gt_text.py \
        --config config/smart_turn.yaml \
        --infer-root results/qwen_audio_realtime \
        --model-key qwen_audio_realtime \
        --dataset ez_zh,ez_en
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from infer_common import load_config, project_root_from_config
from gt_text_utils import load_dataset_gt_texts


def _lang_name(lang: str) -> str:
    return "Chinese" if lang == "zh" else "English"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--infer-root", default=None)
    parser.add_argument("--model-key", default=None,
                        help="comma-separated model keys; default: all model dirs")
    parser.add_argument("--dataset", default="ez_zh,ez_en",
                        help="comma-separated dataset keys")
    parser.add_argument("--task", default=None,
                        help="optional task filter")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = project_root_from_config(args.config)
    infer_root = os.path.abspath(
        args.infer_root or os.path.join(root, cfg["runtime"]["results_root"]))
    asr_cfg = cfg.get("asr", {})
    aligner_model = asr_cfg.get("aligner_model")
    if not aligner_model:
        raise SystemExit("config.asr.aligner_model is not configured")

    if args.model_key:
        model_keys = [k.strip() for k in args.model_key.split(",") if k.strip()]
    else:
        model_keys = [k for k in cfg["models"]
                      if os.path.isdir(os.path.join(infer_root, k))]
    datasets = [k.strip() for k in args.dataset.split(",") if k.strip()]

    import torch
    from qwen_asr import Qwen3ForcedAligner

    device = f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu"
    print(f"[gt-align] loading aligner={aligner_model} device={device}")
    aligner = Qwen3ForcedAligner.from_pretrained(
        aligner_model,
        dtype=torch.bfloat16,
        device_map=device,
    )

    done = skipped = failed = 0
    for model_key in model_keys:
        for ds_name in datasets:
            ds = cfg["datasets"].get(ds_name)
            if not ds:
                continue
            task_keys = list(ds["tasks"].keys())
            if args.task:
                task_keys = [t for t in task_keys if t == args.task]
            for task in task_keys:
                task_dir = os.path.join(infer_root, model_key, ds_name, task)
                if not os.path.isdir(task_dir):
                    continue
                gt_texts = load_dataset_gt_texts(root, ds, task)
                if not gt_texts:
                    print(f"[gt-align] skip {ds_name}/{task}: no GT text")
                    continue
                lang = _lang_name(ds.get("lang", "zh"))
                print(f"[gt-align] {model_key}/{ds_name}/{task}: "
                      f"{len(gt_texts)} GT texts")
                for name in sorted(os.listdir(task_dir)):
                    sample_dir = os.path.join(task_dir, name)
                    if not os.path.isdir(sample_dir):
                        continue
                    text = (gt_texts.get(name) or "").strip()
                    if not text:
                        continue
                    wav = os.path.join(sample_dir, "input.wav")
                    if not os.path.exists(wav):
                        continue
                    out_path = os.path.join(sample_dir, "input_gt.json")
                    if os.path.exists(out_path) and not args.overwrite:
                        skipped += 1
                        continue
                    try:
                        aligned = aligner.align(audio=wav, text=text, language=lang)
                        items = aligned[0].items if aligned else None
                        chunks = []
                        for wr in (items or []):
                            chunks.append({
                                "text": wr.text,
                                "timestamp": [float(wr.start_time), float(wr.end_time)],
                            })
                        if not chunks:
                            raise RuntimeError("empty alignment result")
                        payload = {
                            "text": text,
                            "chunks": chunks,
                            "source": "ground_truth_aligner",
                            "language": lang,
                            "aligner_model": aligner_model,
                        }
                        tmp = out_path + ".tmp"
                        with open(tmp, "w", encoding="utf-8") as f:
                            json.dump(payload, f, ensure_ascii=False, indent=4)
                            f.flush()
                            os.fsync(f.fileno())
                        os.replace(tmp, out_path)
                        done += 1
                        if done % 100 == 0:
                            print(f"[gt-align]   done={done} skipped={skipped} "
                                  f"failed={failed}")
                    except Exception as e:
                        failed += 1
                        print(f"[gt-align] FAIL {sample_dir}: "
                              f"{type(e).__name__}: {e}", file=sys.stderr)

    print(f"[gt-align] done: {done} skipped: {skipped} failed: {failed}")


if __name__ == "__main__":
    main()
