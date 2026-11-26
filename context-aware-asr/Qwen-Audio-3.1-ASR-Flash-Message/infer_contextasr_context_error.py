#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ContextASR-Speech_Mandarin x qwen-audio-3.1-asr-flash-message — context_error setting.

Self-contained inference script for the "context_error" setting, using the
WebSocket duplex API of qwen-audio-3.1-asr-flash-message:

context_error: a fine-grained variant where the entity list is polluted with
phonetically similar WRONG words (correct and polluted entities coexist) — it
probes robustness to wrong context. The polluted entities are parsed from the
--input jsonl (a derived variant, not part of the official HF dataset) and
formatted into the SAME template the fine setting uses, so the only difference
vs fine_grained_ctx is the entity list content.

Inputs: --input (context-error jsonl) + --bench_root (official manifest for
audio/duration/reference; joined by key).
  - audio is converted to PCM16/16k/mono and binary-streamed at full speed
    (100 ms chunks; the server accepts faster-than-realtime feeding);
  - context is injected via payload.input.context of the run-task request
    (message-style input_text); the ctxless setting injects nothing;
  - keep_dialect=False / disfluency_removal_enabled=False, matching the bare
    transcription protocol of the HTTP flash variant.

The prompt is taken verbatim from the ContextASR paper (the prompts designed for
Qwen2.5-Omni), with the single modification of "English audio" -> "Chinese audio"
(this subset is Mandarin). The original wording (including "may contains") is
preserved for protocol fidelity.

Usage:
  export DASHSCOPE_API_KEY=sk-...        # or put the key in a .api_key file
  python infer_contextasr_context_error.py \
      --input context_error_infer_input.jsonl \
      --bench_root ContextASR-Speech_Mandarin.jsonl \
      --out results/context_error/predictions.jsonl \
      [--limit 2] [--workers 16]

  --bench_root defaults to ./ContextASR-Speech_Mandarin.jsonl; audio files are
  resolved relative to the bench_root directory (manifest field "audio").
  DASHSCOPE_WS_ENDPOINT overrides the default public endpoint; when a
  workspace-specific endpoint is used, its workspace id is sent automatically.

Output: one JSON object per line, schema:
  {"key", "setting", "pred_text", "error", "task_id", "usage", "n_sentences",
   "context_len", "elapsed"}
Resume: per key, the last record wins; keys whose last record has no error are
skipped. Exits 1 if any record errored in this run. wav.scp / ref.txt snapshots
are rewritten next to --out on each run (pure function of the manifest).
"""

import argparse
import json
import os
import re
import threading
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import websocket

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL = "qwen-audio-3.1-asr-flash-message"
# Public DashScope WS endpoint; override with DASHSCOPE_WS_ENDPOINT if your
# account uses a workspace-specific domain (its workspace id is then derived
# from the host and sent as X-DashScope-WorkSpace).
WS_ENDPOINT = os.environ.get(
    "DASHSCOPE_WS_ENDPOINT",
    "wss://dashscope.aliyuncs.com/api-ws/v1/inference",
)
_host = WS_ENDPOINT.split("//", 1)[1].split("/", 1)[0]
WORKSPACE_ID = "" if _host == "dashscope.aliyuncs.com" else _host.split(".", 1)[0]

SETTING = "context_error"

CTX_LIMIT = 400
DUR_LIMIT = 300.0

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


CTX_RE = re.compile(r"领域标签[:：]\s*(.+?)，实体词列表[:：]\s*(.+)")


def build_context(bare_ctx):
    """context_error: parse the polluted context field into the paper fine template."""
    m = CTX_RE.match(bare_ctx.strip())
    if not m:
        raise SystemExit(f"[abort] cannot parse context field: {bare_ctx[:80]!r}")
    return PROMPT.format(domain=m.group(1).strip(), entities=m.group(2).strip())


def load_pcm16(audio_path):
    """wav -> PCM16/16k/mono bytes. ContextASR audio is 16k mono wav."""
    with wave.open(audio_path, "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if (sr, ch, sw) != (16000, 1, 2):
            raise SystemExit(f"[abort] unexpected audio format "
                             f"{sr}Hz/{ch}ch/{sw*8}bit: {audio_path}")
        return w.readframes(w.getnframes())


def transcribe_ws(api_key, audio_path, context_text, timeout=300, max_retry=3):
    """Stream one audio over WS. Returns (text, error, meta); text is the
    sentence texts joined without separators (each sentence already carries
    its punctuation, matching the HTTP flash output style)."""
    pcm = load_pcm16(audio_path)
    last_err = None
    for attempt in range(1, max_retry + 1):
        task_id = str(uuid.uuid4())
        request_input = {}
        if context_text:
            request_input["context"] = [{"role": "user",
                                          "content": [{"type": "input_text",
                                                        "text": context_text}]}]
        request = {
            "header": {"action": "run-task", "task_id": task_id,
                       "streaming": "duplex"},
            "payload": {
                "task_group": "audio", "task": "asr", "function": "recognition",
                "model": MODEL,
                "parameters": {"format": "pcm", "sample_rate": 16000,
                               "intermediate_result_enabled": False,
                               "disfluency_removal_enabled": False,
                               "keep_dialect": False,
                               "vad_model": "far_field_meeting_16k"},
                "input": request_input,
            },
        }
        headers = ["Authorization: Bearer " + api_key,
                   "User-Agent: contextasr-eval/1.0"]
        if WORKSPACE_ID:
            headers.append("X-DashScope-WorkSpace: " + WORKSPACE_ID)
        ws = None
        try:
            ws = websocket.create_connection(
                WS_ENDPOINT, header=headers,
                timeout=timeout, enable_multithread=True)
            ws.send(json.dumps(request, ensure_ascii=False))
            first = json.loads(ws.recv())
            if first.get("header", {}).get("event") != "task-started":
                return "", f"ws-start: {json.dumps(first, ensure_ascii=False)[:200]}", {}

            sentences, usage = {}, {}
            done = threading.Event()
            recv_err = []

            def receiver():
                try:
                    while not done.is_set():
                        e = json.loads(ws.recv())
                        name = e.get("header", {}).get("event")
                        p = e.get("payload", {})
                        if name == "result-generated":
                            s = p.get("output", {}).get("sentence", {})
                            if s.get("sentence_end") and s.get("text"):
                                sentences[int(s.get("sentence_id") or 0)] = s["text"]
                            if isinstance(p.get("usage"), dict):
                                usage.update(p["usage"])
                        elif name == "task-finished":
                            if isinstance(p.get("usage"), dict):
                                usage.update(p["usage"])
                            done.set()
                        elif name == "task-failed":
                            recv_err.append(f"task-failed: "
                                            f"{json.dumps(e, ensure_ascii=False)[:200]}")
                            done.set()
                except Exception as exc:
                    recv_err.append(f"recv: {type(exc).__name__}: {exc}")
                    done.set()

            threading.Thread(target=receiver, daemon=True).start()
            chunk = 16000 * 2 * 100 // 1000  # 100 ms blocks, full-speed feeding
            for off in range(0, len(pcm), chunk):
                if done.is_set():
                    break
                ws.send_binary(pcm[off:off + chunk])
            if recv_err:
                raise RuntimeError(recv_err[0])
            ws.send(json.dumps({"header": {"action": "finish-task",
                                            "task_id": task_id,
                                            "streaming": "duplex"},
                                 "payload": {"input": {}}}))
            if not done.wait(timeout=timeout):
                raise RuntimeError("timeout waiting for task-finished after finish-task")
            if recv_err:
                raise RuntimeError(recv_err[0])
            text = "".join(sentences[k] for k in sorted(sentences))
            return text, "", {"task_id": task_id, "usage": usage,
                              "n_sentences": len(sentences)}
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:180]}"
            time.sleep(2 * attempt)
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass
    return "", f"max_retry_exceeded: {last_err}", {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output jsonl (resume by key)")
    ap.add_argument("--input", required=True,
                    help="context-error jsonl (key + polluted context field)")
    ap.add_argument("--bench_root", default="ContextASR-Speech_Mandarin.jsonl",
                    help="path to ContextASR-Speech_Mandarin.jsonl; audio files "
                         "are resolved relative to its directory")
    ap.add_argument("--workers", type=int, default=16)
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

    # polluted context strings per key from the variant input
    polluted = {}
    for line in Path(args.input).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            polluted[row["key"]] = row["context"]
    print(f"[info] context-error input: {len(polluted)} keys")

    items, problems = [], []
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
            problems.append(f"duration over limit: {key}")
            continue
        if key not in polluted:
            problems.append(f"key not in context-error input: {key}")
            continue
        context = build_context(polluted[key])
        if len(context) > CTX_LIMIT:
            problems.append(f"prompt over limit: {key}")
            continue
        items.append((key, audio, context, r["text"].strip()))
    if problems:
        for p in problems[:10]:
            print(f"[check] {p}")
        raise SystemExit("[abort] validation failed (truncation by --limit is "
                         "expected; full-set failures need investigation)")

    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with (out_file.parent / "wav.scp").open("w", encoding="utf-8") as f:
        for key, audio, _, _ in items:
            f.write(f"{key} {audio}\n")
    with (out_file.parent / "ref.txt").open("w", encoding="utf-8") as f:
        for key, _, _, text in items:
            f.write(f"{key} {text}\n")

    last = {}
    if args.resume and out_file.exists():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    last[rec["key"]] = rec
                except Exception:
                    pass
    done = {k for k, r in last.items() if not r.get("error")}
    todo = [(k, a, c) for k, a, c, _ in items if k not in done]
    print(f"[info] setting={SETTING} total {len(items)}, resumed {len(done)}, "
          f"to run {len(todo)}, workers {args.workers}, model={MODEL}", flush=True)

    api_key = load_api_key()
    write_lock = threading.Lock()
    fout = out_file.open("a", encoding="utf-8")

    def process(key, audio, context):
        t0 = time.time()
        pred, err, meta = transcribe_ws(api_key, audio, context)
        rec = {"key": key, "setting": SETTING, "pred_text": pred, "error": err,
               "task_id": meta.get("task_id"), "usage": meta.get("usage"),
               "n_sentences": meta.get("n_sentences"), "context_len": len(context),
               "elapsed": round(time.time() - t0, 2)}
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
                              f"pred[:50]={rec['pred_text'][:50]!r}", flush=True)
            except Exception as e:
                n_err += 1
                print(f"[{completed}/{len(items)}] FAILED {futures[fut]}: {e}", flush=True)
    fout.close()
    print(f"[done] {out_file} ({n_err} errors this run)")
    if n_err:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
