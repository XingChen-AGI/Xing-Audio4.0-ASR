#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared metric dispatcher for ContextASR-Speech_Mandarin (official caliber).

Runs the official ContextASR-Bench evaluation (vendored byte-identical under
kit/evaluation/, MIT licensed) over a model's predictions and reports
corpus-level micro-averaged WER / NE-WER / NE-FNR:

    WER    = sum(I+D+S) / sum(T)
    NE-WER = sum(ne_I+ne_D+ne_S) / sum(ne_T)
    NE-FNR = 1 - sum(H) / sum(ne_T)

Pipeline (each step is a subprocess over the vendored official code):

  predictions.jsonl --(hyp extract)--> hyp.txt
        --normalize (default)--> kit/cn_tn.py --to_upper --> kit/postprocess_codeswitching.py
        --> kit/evaluation/merge_result_for_contextasr_evaluation.py  (Result.jsonl)
        --> kit/evaluation/prepare_asr_result_for_metrics.py           (Prepared.jsonl)
        --> kit/evaluation/calculate_metrics.py                        (Metrics.jsonl)
        --> micro aggregation (this script)

Why the optional normalization matters (the "--normalize" flag):
the reference transcripts write numbers in Chinese characters while ASR systems
often emit Arabic digits. The official tokenizer does NOT convert digits, so
feeding raw predictions inflates WER noticeably (in our measurements the same
model scored ~4.3% raw vs ~1.22% normalized). --normalize (default ON) applies
cn_text_norm-style ITN + uppercasing (kit/cn_tn.py, derived from the open-source
chn_text_norm project) plus codeswitching cleanup before the official chain.
Pass --no-normalize for the strictly-native official protocol.

Usage:
  python kit/run_official_metrics.py \
      --pred <model_dir>/results/ctxless/predictions.jsonl \
      --bench_root ContextASR-Speech_Mandarin.jsonl \
      [--tag my_model_ctxless] [--metric {wer,ne_wer,ne_fnr,all}] [--no-normalize]

Artifacts (Result / Prepared / Metrics jsonl) are written next to --pred.
The three per-model entry points compute_wer.py / compute_ne_wer.py /
compute_ne_fnr.py are thin wrappers that fix --metric and forward all args.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

KIT_DIR = Path(__file__).resolve().parent
EVAL_DIR = KIT_DIR / "evaluation"
PREPARE_TIMEOUT = 1800  # official prepare/calculate use fork pools that can be slow


def sh(cmd):
    """Run one pipeline step; abort loudly on failure."""
    print("[step] " + " ".join(str(c) for c in cmd), flush=True)
    env = dict(__import__("os").environ, PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([str(c) for c in cmd], check=True, env=env,
                   timeout=PREPARE_TIMEOUT)


def extract_hyp(pred_jsonl: Path, hyp_txt: Path) -> int:
    """predictions.jsonl -> 'key<TAB>pred_text' lines; per key the last record wins."""
    last = {}
    for line in pred_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        last[rec["key"]] = rec
    bad = [k for k, r in last.items() if r.get("error")]
    if bad:
        raise SystemExit(f"[abort] {len(bad)} keys ended in error (e.g. {bad[0]}); "
                         "finish/retry inference first")
    with hyp_txt.open("w", encoding="utf-8") as f:
        for key, rec in last.items():
            text = str(rec.get("pred_text", "")).replace("\t", " ").replace("\n", " ")
            f.write(f"{key}\t{text}\n")
    return len(last)


def aggregate(metrics_jsonl: Path) -> dict:
    """Corpus-level micro aggregation over the official Metrics.jsonl.

    Note: the vendored merge script always records the single model under the
    literal key "system_key" (its CLI model-name argument only reaches the
    output filename), so we simply aggregate the sole asr_info entry.
    """
    wer = {"I": 0, "D": 0, "S": 0, "T": 0}
    ne = {"I": 0, "D": 0, "S": 0, "T": 0}
    fnr = {"H": 0, "T": 0}
    n = 0
    for line in metrics_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        infos = rec.get("asr_info", {})
        if not infos:
            continue
        info = next(iter(infos.values()))
        n += 1
        w = info.get("wer_info", {})
        for k in wer:
            wer[k] += w.get(k, 0)
        e = info.get("ne_wer_info", {})
        for k in ne:
            ne[k] += e.get(k, 0)
        g = info.get("ne_fnr_info", {})
        fnr["H"] += g.get("H", 0)
        fnr["T"] += g.get("T", 0)
    return {
        "n_records": n,
        "wer": 100.0 * (wer["I"] + wer["D"] + wer["S"]) / wer["T"] if wer["T"] else 0.0,
        "ne_wer": 100.0 * (ne["I"] + ne["D"] + ne["S"]) / ne["T"] if ne["T"] else 0.0,
        "ne_fnr": 100.0 * (1 - fnr["H"] / fnr["T"]) if fnr["T"] else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="predictions jsonl from the infer scripts")
    ap.add_argument("--bench_root", required=True,
                    help="ContextASR-Speech_Mandarin.jsonl (official manifest/root)")
    ap.add_argument("--tag", default="",
                    help="model name recorded in the Result jsonl and used in output "
                         "filenames (default: predictions filename stem)")
    ap.add_argument("--metric", default="all",
                    choices=["wer", "ne_wer", "ne_fnr", "all"])
    ap.add_argument("--no_normalize", dest="normalize", action="store_false",
                    help="skip cn_tn/postprocess preprocessing and feed raw "
                         "predictions to the official chain (strictly-native "
                         "official protocol; numbers will be higher for systems "
                         "emitting Arabic digits)")
    ap.set_defaults(normalize=True)
    args = ap.parse_args()

    pred = Path(args.pred).resolve()
    bench_root = Path(args.bench_root).resolve()
    tag = args.tag or pred.stem
    out_dir = pred.parent
    hyp = out_dir / f"{tag}.hyp.txt"

    n = extract_hyp(pred, hyp)
    print(f"[hyp] {n} keys -> {hyp}")

    if args.normalize:
        tn = out_dir / f"{tag}.hyp.tn.txt"
        pp = out_dir / f"{tag}.hyp.tn.pp.txt"
        sh([sys.executable, KIT_DIR / "cn_tn.py", "--to_upper", "--format", "ark",
            hyp, tn])
        sh([sys.executable, KIT_DIR / "postprocess_codeswitching.py", tn, pp])
        final_hyp = pp
    else:
        final_hyp = hyp

    result = out_dir / f"ContextASR_Speech_ZH_{tag}_Result.jsonl"
    prepared = out_dir / f"ContextASR_Speech_ZH_{tag}_Prepared.jsonl"
    metrics = out_dir / f"ContextASR_Speech_ZH_{tag}_Metrics.jsonl"
    sh([sys.executable, EVAL_DIR / "merge_result_for_contextasr_evaluation.py",
        bench_root, final_hyp, result, tag])
    sh([sys.executable, EVAL_DIR / "prepare_asr_result_for_metrics.py",
        result, prepared])
    sh([sys.executable, EVAL_DIR / "calculate_metrics.py", prepared, metrics])

    m = aggregate(metrics)
    print(f"\n===== official metrics ({'normalized' if args.normalize else 'raw'} hyp, "
          f"{m['n_records']} records) =====")
    if args.metric in ("wer", "all"):
        print(f"WER:    {m['wer']:.2f}%")
    if args.metric in ("ne_wer", "all"):
        print(f"NE-WER: {m['ne_wer']:.2f}%")
    if args.metric in ("ne_fnr", "all"):
        print(f"NE-FNR: {m['ne_fnr']:.2f}%")


if __name__ == "__main__":
    main()
