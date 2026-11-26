#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ContextASR-Speech_Mandarin x qwen-audio-3.1-asr-flash — context_error setting.

Self-contained inference script for the "context_error" setting: a variant of
fine_grained_ctx where the entity list is polluted with phonetically similar
WRONG words (e.g. the correct "极速借呗" appears next to the injected
"极速锲呗"). It probes whether the model exploits or gets misled by wrong
context when correct and incorrect entities coexist.

Inputs:
  --input      the context-error jsonl: {"key", "context": "领域标签: X，
               实体词列表：…correct and polluted entities mixed…", ...}
               (derived variant — not part of the official HF dataset; see the
               top-level README on how it was produced)
  --bench_root the official manifest, providing audio path / duration /
               reference for each key (joined by key)

The polluted entity list is parsed back out of the pre-rendered context field
and formatted into the SAME paper fine-grained template used by
infer_contextasr_fine.py (verbatim, "English audio" -> "Chinese audio" being
the only modification) — so context_error differs from fine_grained_ctx ONLY
in the entity list content.

Usage:
  export DASHSCOPE_API_KEY=sk-...        # or put the key in a .api_key file
  python infer_contextasr_context_error.py \
      --input context_error_infer_input.jsonl \
      --bench_root ContextASR-Speech_Mandarin.jsonl \
      --out results/context_error/predictions.jsonl \
      [--limit 2] [--workers 16]

Output/resume schema identical to the other settings (see
infer_contextasr_ctxless.py). Score with compute_*.py against --bench_root.
"""

import argparse
import base64
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL = "qwen-audio-3.1-asr-flash"
URL = os.environ.get(
    "DASHSCOPE_BASE_URL",
    "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
).rstrip("/")

SETTING = "context_error"

CTX_LIMIT = 400
DUR_LIMIT = 300.0

# Paper fine-grained template, verbatim except "English audio" -> "Chinese audio"
# (identical to infer_contextasr_fine.py).
PROMPT = ("This audio belongs to the {domain} field and may contains the following "
          "words or phrases: {entities}. Transcribe the Chinese audio into text, "
          "ensuring all punctuation marks are included.")

# pre-rendered context field -> (domain, polluted entity string)
CTX_RE = re.compile(r"领域标签[:：]\s*(.+?)，实体词列表[:：]\s*(.+)")

_print_lock = threading.Lock()


def load_api_key():
    if os.environ.get("DASHSCOPE_API_KEY"):
        return os.environ["DASHSCOPE_API_KEY"]
    key_file = SCRIPT_DIR / ".api_key"
    if key_file.is_file():
        return key_file.read_text(encoding="utf-8").strip()
    raise SystemExit("[abort] no API key found (env DASHSCOPE_API_KEY or .api_key file)")


def parse_context_field(bare):
    m = CTX_RE.match(bare.strip())
    if not m:
        raise SystemExit(f"[abort] cannot parse context field: {bare[:80]!r}")
    return m.group(1).strip(), m.group(2).strip()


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
    ap.add_argument("--input", required=True,
                    help="context-error jsonl (key + polluted context field)")
    ap.add_argument("--out", required=True, help="output jsonl (resume by key)")
    ap.add_argument("--bench_root", default="ContextASR-Speech_Mandarin.jsonl",
                    help="official manifest; audio/duration/reference per key")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--fmt", default="wav")
    ap.add_argument("--sample_rate", type=int, default=16000)
    ap.add_argument("--limit", type=int, default=0,
                    help="only run the first N utterances (0 = all; smoke test)")
    ap.add_argument("--no_resume", dest="resume", action="store_false")
    ap.set_defaults(resume=True)
    args = ap.parse_args()

    # polluted (domain, entities) per key from the variant input
    polluted = {}
    for line in Path(args.input).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        polluted[row["key"]] = parse_context_field(row["context"])
    print(f"[info] context-error input: {len(polluted)} keys")

    bench_root = Path(args.bench_root).resolve()
    recs = [json.loads(l) for l in bench_root.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    if args.limit > 0:
        recs = recs[: args.limit]

    items, problems = [], []
    seen = set()
    for r in recs:
        key = r["uniq_id"]
        if key in seen:
            problems.append(f"duplicate uniq_id: {key}")
            continue
        seen.add(key)
        if key not in polluted:
            problems.append(f"key not in context-error input: {key}")
            continue
        audio = str((bench_root.parent / r["audio"]).resolve())
        if not Path(audio).is_file():
            problems.append(f"audio not found: {audio}")
            continue
        if float(r["duration"]) > DUR_LIMIT:
            problems.append(f"duration over {DUR_LIMIT}s: {key}")
            continue
        domain, entities = polluted[key]
        context = PROMPT.format(domain=domain, entities=entities)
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

    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with (out_file.parent / "wav.scp").open("w", encoding="utf-8") as f:
        for key, audio, _, _ in items:
            f.write(f"{key} {audio}\n")
    with (out_file.parent / "ref.txt").open("w", encoding="utf-8") as f:
        for key, _, _, text in items:
            f.write(f"{key} {text}\n")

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
