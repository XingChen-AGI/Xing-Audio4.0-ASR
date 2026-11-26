#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ContextASR-Speech_Mandarin x Doubao SeedASR 2.0 — context_error setting.

Self-contained inference script for the "context_error" setting: a variant of
fine_grained_ctx where the entity list is polluted with phonetically similar
WRONG words (e.g. the correct "极速借呗" appears next to the injected
"极速锲呗"). It probes whether the model exploits or gets misled by wrong
context when correct and incorrect entities coexist.

Doubao (ByteDance Volcanoengine) SeedASR 2.0 standard file-transcription API:
resource `volc.seedasr.auc`, asynchronous submit/query protocol, X-Api-Key
auth. The API has NO free-text prompt channel — context goes through the
structured `request.corpus.context` field, which is a JSON-serialized STRING
(not a nested object):

    context_error  ->  fine_grained_ctx mapping, but the hotwords carry the
                       POLLUTED entity list (correct + injected wrong words
                       mixed, parsed back out of the --input context field)

Local audio is inlined as base64 `audio.data` (the official docs only
document `audio.url` for this endpoint; `audio.data` is accepted in practice).
X-Api-Status-Code 20000003 "[Normal silence audio]" is a NORMAL terminal
state -> pred_text="" with error="" and silence=true (not an error).

Inputs:
  --input      the context-error jsonl: {"key", "context": "领域标签: X，
               实体词列表：…correct and polluted entities mixed…", ...}
               (derived variant — not part of the official HF dataset; see the
               top-level README on how it was produced)
  --bench_root the official manifest, providing audio path / reference for each
               key (joined by key; drives the run)

Usage:
  export DOUBAO_API_KEY=...              # or put the key in a .api_key file
  python infer_contextasr_context_error.py \
      --input context_error_infer_input.jsonl \
      --bench_root ContextASR-Speech_Mandarin.jsonl \
      --out results/context_error/predictions.jsonl \
      [--limit 2] [--workers 8]

Output: one JSON object per line, schema:
  {"key", "setting", "pred_text", "error", "request_id", "logid",
   "silence", "corpus", "elapsed"}
Resume: per key, the last record wins; keys whose last record has no error are
skipped. Exits 1 if any record errored in this run. wav.scp / ref.txt snapshots
are rewritten next to --out on each run (pure function of the manifest).
"""

import argparse
import base64
import json
import os
import re
import threading
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL = "doubao-seedasr-2.0"
RESOURCE_ID = "volc.seedasr.auc"  # SeedASR 2.0 standard (1.0 would be volc.bigasr.auc)
SUBMIT_URL = "https://openspeech.bytedance.com/api/v3/auc/bigmodel/submit"
QUERY_URL = "https://openspeech.bytedance.com/api/v3/auc/bigmodel/query"

SETTING = "context_error"

HOTWORDS_LIMIT = 5000    # API limit for direct-pass hotwords
REQUEST_TIMEOUT = 120
POLL_INTERVAL = 2
MAX_POLL_SECONDS = 30 * 60
MAX_SUBMIT_ATTEMPTS = 3
MAX_QUERY_ERRORS = 5

_print_lock = threading.Lock()
_tls = threading.local()


def get_session():
    # one Session per worker thread (requests.Session is not thread-safe)
    if not hasattr(_tls, "session"):
        _tls.session = requests.Session()
    return _tls.session


def load_api_key():
    if os.environ.get("DOUBAO_API_KEY"):
        return os.environ["DOUBAO_API_KEY"]
    key_file = SCRIPT_DIR / ".api_key"
    if key_file.is_file():
        return key_file.read_text(encoding="utf-8").strip()
    raise SystemExit("[abort] no API key found (env DOUBAO_API_KEY or .api_key file)")


def make_headers(api_key, request_id, logid=""):
    # New-console auth: single X-Api-Key header (no app-key/access-key pair)
    headers = {
        "X-Api-Resource-Id": RESOURCE_ID,
        "X-Api-Request-Id": request_id,
        "X-Api-Sequence": "-1",
        "X-Api-Key": api_key,
    }
    if logid:
        headers["X-Tt-Logid"] = logid
    return headers


def audio_format(audio_path):
    suffix = Path(audio_path).suffix.lower().lstrip(".")
    return "wav" if suffix in {"", "wave"} else suffix


def audio_rate(audio_path, default=16000):
    if audio_format(audio_path) == "wav":
        try:
            with wave.open(str(audio_path), "rb") as wav_file:
                return wav_file.getframerate()
        except wave.Error:
            pass
    return default


# pre-rendered context field -> (domain, polluted entity string)
CTX_RE = re.compile(r"领域标签[:：]\s*(.+?)，实体词列表[:：]\s*(.+)")


def parse_context_field(bare):
    m = CTX_RE.match(bare.strip())
    if not m:
        raise SystemExit(f"[abort] cannot parse context field: {bare[:80]!r}")
    return m.group(1).strip(), m.group(2).strip()


def split_entities(entity_str):
    """Polluted entity string -> word list. The render uses ", " as separator;
    entities may contain inner spaces but never commas."""
    return [w.strip() for w in entity_str.split(",") if w.strip()]


def build_corpus(domain, entity_words):
    """context_error: fine mapping with the POLLUTED entity list as hotwords."""
    return {
        "hotwords": [{"word": w} for w in entity_words],
        "context_type": "dialog_ctx",
        "context_data": [{"text": domain}],
    }


def transcribe(api_key, audio_path, corpus):
    """One submit + poll cycle. Returns (pred_text, error, meta).

    corpus = inner object of request.corpus.context (serialized to a JSON
    string here — the API takes a string, not a nested object); None = ctxless.
    """
    request_id = str(uuid.uuid4())
    body = {
        "user": {"uid": "contextasr_open_api_kit"},
        "audio": {
            "data": base64.b64encode(Path(audio_path).read_bytes()).decode("utf-8"),
            "format": audio_format(audio_path),
            "rate": audio_rate(audio_path),
        },
        "request": {"model_name": "bigmodel", "enable_itn": True},
    }
    if corpus is not None:
        body["request"]["corpus"] = {
            "context": json.dumps(corpus, ensure_ascii=False)
        }

    session = get_session()
    last_err = None
    for attempt in range(1, MAX_SUBMIT_ATTEMPTS + 1):
        try:
            resp = session.post(SUBMIT_URL, json=body,
                                headers=make_headers(api_key, request_id),
                                timeout=REQUEST_TIMEOUT)
            code = resp.headers.get("X-Api-Status-Code", "")
            if code == "20000000":
                logid = resp.headers.get("X-Tt-Logid", "")
                break
            last_err = (f"code={code} http={resp.status_code} "
                        f"{resp.text[:200]}")
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 * attempt)
                continue
            return "", f"submit failed: {last_err}", {}
        except requests.exceptions.RequestException as e:
            last_err = str(e)[:200]
            time.sleep(2 * attempt)
    else:
        return "", f"max_retry_exceeded: {last_err}", {}

    deadline = time.monotonic() + MAX_POLL_SECONDS
    consecutive_errors = 0
    while time.monotonic() < deadline:
        try:
            resp = session.post(QUERY_URL, json={},
                                headers=make_headers(api_key, request_id, logid),
                                timeout=REQUEST_TIMEOUT)
            consecutive_errors = 0
        except requests.exceptions.RequestException as e:
            consecutive_errors += 1
            if consecutive_errors >= MAX_QUERY_ERRORS:
                return "", f"query failed: {str(e)[:200]}", {}
            time.sleep(POLL_INTERVAL)
            continue

        code = resp.headers.get("X-Api-Status-Code", "")
        if code == "20000000":
            try:
                text = resp.json().get("result", {}).get("text", "").strip()
            except ValueError as e:
                return "", f"invalid json: {e}", {}
            return text, "", {"request_id": request_id, "logid": logid}
        if code == "20000003":
            # "[Normal silence audio]" — normal terminal state, no valid speech
            return "", "", {"request_id": request_id, "logid": logid,
                            "silence": True}
        if code in {"20000001", "20000002"}:  # queued / processing
            time.sleep(POLL_INTERVAL)
            continue
        return "", (f"query failed: code={code} http={resp.status_code} "
                    f"message={resp.headers.get('X-Api-Message', '')} "
                    f"{resp.text[:200]}"), {}
    return "", f"timeout after {MAX_POLL_SECONDS}s", {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output jsonl (resume by key)")
    ap.add_argument("--input", required=True,
                    help="context-error jsonl (polluted entity lists), keyed by "
                         "the bench uniq_id")
    ap.add_argument("--bench_root", default="ContextASR-Speech_Mandarin.jsonl",
                    help="path to ContextASR-Speech_Mandarin.jsonl; audio files "
                         "are resolved relative to its directory")
    ap.add_argument("--workers", type=int, default=8,
                    help="concurrency (each worker = one submit+poll thread)")
    ap.add_argument("--limit", type=int, default=0,
                    help="only run the first N utterances (0 = all; smoke test)")
    ap.add_argument("--no_resume", dest="resume", action="store_false")
    ap.set_defaults(resume=True)
    args = ap.parse_args()

    polluted = {}
    for line in Path(args.input).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            polluted[row["key"]] = parse_context_field(row["context"])
    print(f"[info] context-error input: {len(polluted)} keys")

    bench_root = Path(args.bench_root).resolve()
    recs = [json.loads(l) for l in bench_root.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    if args.limit > 0:
        recs = recs[: args.limit]

    # ---- validate and build (key, audio, corpus, ref_text) ----
    items = []
    problems = []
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
        domain, entity_str = polluted[key]
        entity_words = split_entities(entity_str)
        corpus = build_corpus(domain, entity_words)
        if len(entity_words) > HOTWORDS_LIMIT:
            problems.append(f"polluted entity_list over {HOTWORDS_LIMIT}: {key}")
            continue
        items.append((key, audio, corpus, r["text"].strip()))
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
          f"workers {args.workers}, model={MODEL} ({RESOURCE_ID})")

    api_key = load_api_key()
    write_lock = threading.Lock()
    fout = out_file.open("a", encoding="utf-8")

    def process(key, audio, corpus):
        t0 = time.time()
        pred, err, meta = transcribe(api_key, audio, corpus)
        rec = {
            "key": key,
            "setting": SETTING,
            "pred_text": pred,
            "error": err,
            "request_id": meta.get("request_id"),
            "logid": meta.get("logid"),
            "silence": bool(meta.get("silence")),
            "corpus": json.dumps(corpus, ensure_ascii=False) if corpus else None,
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
