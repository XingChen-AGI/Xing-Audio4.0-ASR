#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ContextASR-Speech_Mandarin x qwen-audio-3.1-asr-flash — fine_grained_ctx setting.

Self-contained inference script for the "fine_grained_ctx" setting (the paper's
"context" setting) of the ContextASR-Speech_Mandarin benchmark: the prompt
carries the domain label plus the entity list.

The prompt is taken verbatim from the ContextASR paper (the prompts designed for
Qwen2.5-Omni), with the single modification of "English audio" -> "Chinese audio"
(this subset is Mandarin). The original wording (including "may contains") is
preserved for protocol fidelity.

Usage:
  export DASHSCOPE_API_KEY=sk-...        # or put the key in a .api_key file
  python infer_contextasr_fine.py \
      --bench_root ContextASR-Speech_Mandarin.jsonl \
      --out results/fine/predictions.jsonl \
      [--limit 2] [--workers 16]

  --bench_root defaults to ./ContextASR-Speech_Mandarin.jsonl; audio files are
  resolved relative to the bench_root directory (manifest field "audio").

Output: one JSON object per line, schema:
  {"key", "setting", "pred_text", "error", "request_id", "usage",
   "context_len", "elapsed"}
Resume: per key, the last record wins; keys whose last record has no error are
skipped. Exits 1 if any record errored in this run. wav.scp / ref.txt snapshots
are rewritten next to --out on each run (pure function of the manifest).
"""

import argparse
import base64
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL = "qwen-audio-3.1-asr-flash"
# Public DashScope endpoint; override with DASHSCOPE_BASE_URL if your account
# uses a workspace-specific domain.
URL = os.environ.get(
    "DASHSCOPE_BASE_URL",
    "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
).rstrip("/")

SETTING = "fine_grained_ctx"

CTX_LIMIT = 400      # API input_text context length limit (characters)
DUR_LIMIT = 300.0    # API per-request audio duration limit (seconds)

# Paper prompt, verbatim except "English audio" -> "Chinese audio".
PROMPT = ("This audio belongs to the {domain} field and may contains the following "
          "words or phrases: {entities}. Transcribe the Chinese audio into text, "
          "ensuring all punctuation marks are included.")

_print_lock = threading.Lock()


def load_api_key():
    if os.environ.get("DASHSCOPE_API_KEY"):
        return os.environ["DASHSCOPE_API_KEY"]
    key_file = SCRIPT_DIR / ".api_key"
    if key_file.is_file():
        return key_file.read_text(encoding="utf-8").strip()
    raise SystemExit("[abort] no API key found (env DASHSCOPE_API_KEY or .api_key file)")


def build_context(rec):
    """fine_grained_ctx: domain label + entity list."""
    return PROMPT.format(domain=rec["domain_label"],
                         entities=", ".join(rec["entity_list"]))


def transcribe(api_key, audio_path, sample_rate, fmt, context_text,
               timeout=600, max_retry=3):
    """Transcribe one audio with the context as an input_text message
    (the audio message must come last). Returns (pred_text, error, meta)."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-DashScope-SSE": "disable",
    }
    ext = Path(audio_path).suffix.lower().lstrip(".") or "wav"
    with open(audio_path, "rb") as f:
        data_uri = f"data:audio/{ext};base64,{base64.b64encode(f.read()).decode()}"
    content = []
    if context_text:
        content.append({"type": "input_text", "text": context_text})
    content.append({"type": "input_audio", "input_audio": {"data": data_uri}})
    payload = {
        "model": MODEL,
        "input": {
            "messages": [
                {"role": "user", "content": content}
            ]
        },
        "parameters": {"format": fmt, "sample_rate": str(sample_rate)},
    }

    last_err = None
    for attempt in range(1, max_retry + 1):
        try:
            resp = requests.post(URL, headers=headers, json=payload, timeout=timeout)
            data = resp.json()
            if data.get("output", {}).get("text") is not None:
                meta = {"request_id": data.get("request_id"),
                        "usage": data.get("usage")}
                return data["output"]["text"], "", meta
            code = str(data.get("code", ""))
            msg = str(data.get("message", ""))[:200]
            if resp.status_code in (429, 500, 502, 503, 504) or code in (
                    "Throttling", "ServiceUnavailable", "InternalError"):
                last_err = f"HTTP {resp.status_code} {code}: {msg}"
                time.sleep(2 * attempt)
                continue
            return "", f"HTTP {resp.status_code} {code}: {msg}", {}
        except requests.exceptions.RequestException as e:
            last_err = str(e)[:200]
            time.sleep(2 * attempt)
    return "", f"max_retry_exceeded: {last_err}", {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output jsonl (resume by key)")
    ap.add_argument("--bench_root", default="ContextASR-Speech_Mandarin.jsonl",
                    help="path to ContextASR-Speech_Mandarin.jsonl; audio files "
                         "are resolved relative to its directory")
    ap.add_argument("--workers", type=int, default=16,
                    help="concurrency; 16 workers ~= 150-300 RPM, well below the "
                         "600 RPM limit")
    ap.add_argument("--fmt", default="wav")
    ap.add_argument("--sample_rate", type=int, default=16000)
    ap.add_argument("--limit", type=int, default=0,
                    help="only run the first N utterances (0 = all; smoke test)")
    ap.add_argument("--no_resume", dest="resume", action="store_false")
    ap.set_defaults(resume=True)
    args = ap.parse_args()

    bench_root = Path(args.bench_root).resolve()
    recs = [json.loads(l) for l in bench_root.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    if args.limit > 0:
        recs = recs[: args.limit]

    # ---- validate and build (key, audio, context, text) ----
    items = []
    problems = []
    seen = set()
    for r in recs:
        key = r["uniq_id"]
        if key in seen:
            problems.append(f"duplicate uniq_id: {key}")
            continue
        seen.add(key)
        audio = str((bench_root.parent / r["audio"]).resolve())
        if not Path(audio).is_file():
            problems.append(f"audio not found: {audio}")
            continue
        if float(r["duration"]) > DUR_LIMIT:
            problems.append(f"duration over {DUR_LIMIT}s: {key} {r['duration']}s")
            continue
        context = build_context(r)
        if len(context) > CTX_LIMIT:
            problems.append(f"prompt {len(context)} chars over {CTX_LIMIT}: {key}")
            continue
        items.append((key, audio, context, r["text"].strip()))
    if problems:
        for p in problems[:10]:
            print(f"[check] {p}")
        raise SystemExit(f"[abort] validation failed on {len(problems)} items "
                         "(truncation by --limit is expected; full-set failures "
                         "need investigation)")

    # ---- wav.scp / ref.txt snapshots (pure function of the manifest) ----
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with (out_file.parent / "wav.scp").open("w", encoding="utf-8") as f:
        for key, audio, _, _ in items:
            f.write(f"{key} {audio}\n")
    with (out_file.parent / "ref.txt").open("w", encoding="utf-8") as f:
        for key, _, _, text in items:
            f.write(f"{key} {text}\n")

    # ---- resume: per key the last record wins ----
    done = set()
    if args.resume and out_file.exists():
        last = {}
        for line in out_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    last[rec["key"]] = rec
                except Exception:
                    pass
        done = {k for k, r in last.items() if not r.get("error")}
        print(f"[resume] {len(done)} keys already succeeded, skipping")

    todo = [(k, a, c) for k, a, c, _ in items if k not in done]
    print(f"[info] setting={SETTING} total {len(items)}, to run {len(todo)}, "
          f"workers {args.workers}, model={MODEL}")

    api_key = load_api_key()
    write_lock = threading.Lock()
    fout = out_file.open("a", encoding="utf-8")

    def process(key, audio, context):
        t0 = time.time()
        pred, err, meta = transcribe(api_key, audio, args.sample_rate, args.fmt, context)
        rec = {
            "key": key,
            "setting": SETTING,
            "pred_text": pred,
            "error": err,
            "request_id": meta.get("request_id"),
            "usage": meta.get("usage"),
            "context_len": len(context),
            "elapsed": round(time.time() - t0, 2),
        }
        with write_lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
        return rec

    completed = len(done)
    n_err = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(process, k, a, c): k for k, a, c in todo}
        for fut in as_completed(futures):
            completed += 1
            try:
                rec = fut.result()
                if rec["error"]:
                    n_err += 1
                if completed % 100 == 0 or completed == len(items):
                    with _print_lock:
                        print(f"[{completed}/{len(items)}] errors {n_err} | last "
                              f"{rec['key']} {rec['elapsed']}s "
                              f"pred[:60]={rec['pred_text'][:60]!r}", flush=True)
            except Exception as e:
                n_err += 1
                print(f"[{completed}/{len(items)}] FAILED {futures[fut]}: {e}", flush=True)

    fout.close()
    print(f"[done] {out_file} ({n_err} errors this run)")
    if n_err:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
