#!/usr/bin/env python3
"""StepAudio-3-Realtime turn-taking inference.

Protocol (wss://api.stepfun.com/v1/realtime, OpenAI Realtime compatible):
  client -> server:
    session.update
    input_audio_buffer.append    # base64 PCM16, 24 kHz mono, real-time chunks
    input_audio_buffer.commit    # only when turn_detection is null
    response.create              # only when turn_detection is null
  server -> client:
    session.created / session.updated
    input_audio_buffer.speech_started / speech_stopped  # server_vad only
    response.created / response.audio.delta / response.audio.done
    response.audio_transcript.delta / done
    response.thinking.delta / done
    response.text.delta / done
    response.done
    conversation.item.input_audio_transcription.completed
    error

Files written per sample:
  output.wav           model audio (24 kHz PCM16, wall-clock aligned recorder)
  input.wav            model input audio (24 kHz PCM16, RIFF header)
  input_timeline.json  per-chunk [audio_position, send_time]
  input_timeline.wav   input track on the output.wav timeline
  events.jsonl         all server events plus client timing markers
  replay.jsonl         raw server event replay
  infer_meta.json      session summary and timing anchors

Resume: skip samples with infer_meta.json unless --overwrite is set.
Failed samples are appended to errors.log and the batch continues.

Concurrency: --workers N (default: runtime.concurrency). Each sample uses an
independent WebSocket connection and recorder.

Usage:
    python scripts/infer_stepaudio3_realtime.py \
        --config config/stepaudio.yaml \
        --dataset ez_zh --task complete \
        [--limit N] [--sample-id complete_real_001] [--overwrite] [--workers 4]
"""

import argparse
import asyncio
import base64
import json
import os
import sys
import time

import websockets

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))

from infer_common import (
    SynchronizedRecorder,
    append_log,
    iter_ez_samples,
    iter_label_samples,
    load_config,
    load_input_pcm,
    project_root_from_config,
    write_input_timeline,
    write_pcm16_wav,
    write_result_json,
)


class QuotaError(Exception):
    """StepAudio quota error (HTTP 401/403/429 or quota-related error text)."""

    QUOTA_MARKERS = ("quota", "allocationquota", "arrearage", "insufficient_quota",
                     "exhausted", "billing", "payment required", "rate limit",
                     "ratelimit", "free tier")

    @staticmethod
    def _status_code(value):
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @classmethod
    def is_quota_failure(cls, exc: BaseException = None, message: str = "",
                         status_code: int = None) -> bool:
        msg = (message or "").lower()
        if any(m in msg for m in cls.QUOTA_MARKERS):
            return True
        if cls._status_code(status_code) in (401, 403, 429):
            return True
        if exc is not None:
            status = cls._status_code(
                getattr(exc, "status_code", None)
                or getattr(getattr(exc, "response", None), "status_code", None))
            if status in (401, 403, 429):
                return True
            s = str(exc).lower()
            if any(m in s for m in cls.QUOTA_MARKERS):
                return True
            rcvd = getattr(exc, "rcvd", None)
            if rcvd is not None:
                reason = (getattr(rcvd, "reason", "") or "").lower()
                if any(m in reason for m in cls.QUOTA_MARKERS):
                    return True
        return False


def _expand_env(key: str) -> str:
    """Expand ${VAR} in config values; fail loudly if the variable is missing."""
    if key.startswith("${") and key.endswith("}"):
        var = key[2:-1]
        val = os.environ.get(var)
        if not val:
            raise SystemExit(f"environment variable {var} not set (config api_key)")
        return val
    return key


def _load_pcm_bytes(pcm_path: str) -> bytes:
    with open(pcm_path, "rb") as f:
        return f.read()


async def infer_one(cfg_model: dict, cfg_runtime: dict, input_wav: str,
                    out_dir: str, sample_id: str, api_key: str) -> dict:
    """Run one sample in a realtime WebSocket session.

    With turn_detection=server_vad, the server commits and triggers responses.
    With turn_detection=null, the client must send commit + response.create.
    Both modes keep feeding silence during the observation window.
    """
    url = cfg_model["url"]
    model = cfg_model["model"]
    voice = cfg_model["voice"]
    input_rate = cfg_model["input_rate"]
    output_rate = cfg_model["output_rate"]
    max_output_tokens = cfg_model.get("max_response_output_tokens", 4096)
    observe_timeout = cfg_model["observe_timeout_s"]
    turn_detection = cfg_model.get("turn_detection") or None
    vad_enabled = bool(turn_detection)
    chunk_ms = cfg_runtime["chunk_ms"]
    tail_timeout = cfg_runtime["tail_timeout_s"]
    handshake_timeout = cfg_runtime["handshake_timeout_s"]

    pcm, duration = load_input_pcm(input_wav, input_rate)
    chunk_bytes = input_rate * chunk_ms // 1000 * 2
    record_sec = duration + observe_timeout

    input_wav_path = os.path.join(out_dir, "input.wav")
    write_pcm16_wav(input_wav_path, pcm, input_rate)

    out_wav = os.path.join(out_dir, "output.wav")
    recorder = SynchronizedRecorder(output_rate, record_sec, out_wav)
    recorder_task = None

    events_path = os.path.join(out_dir, "events.jsonl")
    replay_path = os.path.join(out_dir, "replay.jsonl")

    for _p in (events_path, replay_path):
        open(_p, "w", encoding="utf-8").close()

    started = time.time()
    received_bytes = 0
    last_audio_time = started
    first_audio_ts = None
    speech_start_ms = None
    speech_stop_ms = None
    n_responses = 0
    response_done_status = []
    input_transcript = None
    response_transcript = None
    thinking = ""
    response_text = ""
    error_msgs = []
    error_msg = None
    ws_open = [False]
    recorder_started_ts = None
    input_chunks = []          # [[audio_pos_sec, send_ts_local], ...]
    input_end_ts = None

    def log_event(ev: dict, ts: float = None):
        if ts is None:
            ts = time.time() - started
        rec = {"ts_local": round(ts, 3), "event": ev}
        with open(events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def log_replay(ev: dict, ts: float = None):
        if ts is None:
            ts = time.time() - started
        with open(replay_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts_local": round(ts, 3),
                                "event": ev}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    headers = {"Authorization": f"Bearer {api_key}"}

    try:
        async with websockets.connect(url, additional_headers=headers,
                                      max_size=64 * 1024 * 1024,
                                      open_timeout=handshake_timeout) as ws:
            ws_open[0] = True
            pre_events = [(time.time(), {"type": "client.ws_connected"})]

            session_cfg = {
                "type": "session.update",
                "session": {
                    "modalities": ["text", "audio"],
                    "instructions": "",
                    "voice": voice,
                    "input_audio_format": "pcm16",
                    "output_audio_format": "pcm16",
                    "max_response_output_tokens": max_output_tokens,
                },
            }
            if turn_detection:
                session_cfg["session"]["turn_detection"] = dict(turn_detection)
            await ws.send(json.dumps(session_cfg))
            pre_events.append((time.time(), {"type": "client.session_configured"}))

            session_err = None
            while True:
                ev = json.loads(await asyncio.wait_for(
                    ws.recv(), timeout=handshake_timeout))
                pre_events.append((time.time(), ev))
                t = ev.get("type")
                if t == "session.updated":
                    break
                if t == "error":
                    err = ev.get("error", {}) or {}
                    session_err = err.get("message", str(ev))
                    break
            started = time.time()
            for t_arr, ev in pre_events:
                log_event(ev, ts=t_arr - started)
                log_replay(ev, ts=t_arr - started)
            log_event({"type": "client.session_ready"})
            log_replay({"type": "client.session_ready"})
            if session_err is not None:
                raise RuntimeError(f"session.update failed: {session_err}")
            last_audio_time = started
            recorder_task = asyncio.create_task(recorder.run())
            await recorder.wait_started(timeout=handshake_timeout)
            recorder_started_ts = recorder.started_wall_ts - started
            log_event({"type": "client.recorder_started"})
            log_replay({"type": "client.recorder_started"})

            async def sender():
                """Stream input in real time, trigger if needed, then feed silence."""
                nonlocal input_end_ts
                log_event({"type": "client.input_stream_started",
                           "duration_s": round(duration, 3)})
                total = len(pcm)
                pos = 0
                while pos < total:
                    n = min(chunk_bytes, total - pos)
                    piece = pcm[pos:pos + n]
                    await ws.send(json.dumps({
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(piece).decode(),
                    }))
                    input_chunks.append([round(pos / 2 / input_rate, 6),
                                         round(time.time() - started, 6)])
                    await asyncio.sleep(n / 2 / input_rate)
                    pos += n
                input_end_ts = time.time() - started
                log_event({"type": "client.input_stream_ended"}, ts=input_end_ts)

                if vad_enabled:
                    log_event({"type": "client.vad_auto_trigger",
                               "silence_duration_ms":
                                   (turn_detection or {}).get("silence_duration_ms")})
                else:
                    await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
                    log_event({"type": "client.sent_commit"})
                    await asyncio.sleep(0.2)
                    await ws.send(json.dumps({"type": "response.create"}))
                    log_event({"type": "client.sent_create"})

                silence_chunk = b"\x00" * chunk_bytes
                silence_deadline = started + record_sec
                while time.time() < silence_deadline:
                    if not ws_open[0]:
                        break
                    await ws.send(json.dumps({
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(silence_chunk).decode(),
                    }))
                    await asyncio.sleep(chunk_ms / 1000)

            async def receiver():
                nonlocal received_bytes, last_audio_time, speech_start_ms
                nonlocal speech_stop_ms, n_responses, input_transcript
                nonlocal response_transcript, response_text, thinking, first_audio_ts
                async for msg in ws:
                    ev = json.loads(msg)
                    t = ev.get("type")
                    log_event(ev)
                    log_replay(ev)
                    if t == "error" or (t is None and (ev.get("code") or ev.get("message"))):
                        err = ev.get("error", {}) or {}
                        err_msg = (err.get("message") or ev.get("message")
                                   or str(ev))
                        code = err.get("code") or ev.get("code")
                        error_msgs.append(f"{code}: {err_msg}" if code else err_msg)
                        if QuotaError.is_quota_failure(
                                message=f"{code} {err_msg}", status_code=code):
                            raise QuotaError(f"{code}: {err_msg}" if code else err_msg)
                    elif t == "input_audio_buffer.speech_started":
                        speech_start_ms = ev.get("audio_start_ms")
                    elif t == "input_audio_buffer.speech_stopped":
                        speech_stop_ms = ev.get("audio_end_ms")
                    elif t == "response.created":
                        n_responses += 1
                    elif t == "response.audio.delta":
                        audio = base64.b64decode(ev.get("delta", ""))
                        if audio:
                            if first_audio_ts is None:
                                first_audio_ts = round(time.time() - started, 3)
                            await recorder.add(audio)
                            received_bytes += len(audio)
                            last_audio_time = time.time()
                    elif t == "response.audio_transcript.delta":
                        response_transcript = (response_transcript or "") + ev.get("delta", "")
                    elif t == "response.thinking.delta":
                        thinking += ev.get("delta", "")
                    elif t == "response.text.delta":
                        response_text += ev.get("delta", "")
                    elif t == "response.done":
                        status = ev.get("response", {}).get("status")
                        if status:
                            response_done_status.append(status)
                    elif t == "conversation.item.input_audio_transcription.completed":
                        input_transcript = ev.get("transcript")

            send_task = asyncio.create_task(sender())
            recv_task = asyncio.create_task(receiver())
            send_exc = None
            try:
                await send_task
            except Exception as e:
                send_exc = e
            if send_exc is not None and not recv_task.done():
                await asyncio.wait([recv_task], timeout=2.0)

            while recorder.count < recorder.target_samples:
                if send_exc is not None:
                    break
                if time.time() - last_audio_time > tail_timeout:
                    break
                if recv_task.done():
                    break
                await asyncio.sleep(0.05)

            ws_open[0] = False
            if not recv_task.done():
                recv_task.cancel()
                try:
                    await recv_task
                except asyncio.CancelledError:
                    pass
            recv_exc = None
            if recv_task.done() and not recv_task.cancelled():
                recv_exc = recv_task.exception()
            try:
                await ws.close()
            except Exception:
                pass
            if recv_exc is not None:
                raise recv_exc
            if send_exc is not None:
                raise send_exc
    except Exception as e:
        error_msg = f"{type(e).__name__}: {e}"
        raise
    finally:
        recorder.stop()
        if recorder_task is not None:
            await recorder_task
        if input_chunks and recorder_started_ts is not None:
            try:
                write_input_timeline(out_dir, pcm, input_rate, input_chunks,
                                     recorder_started_ts, record_sec)
            except Exception as e:
                print(f"[infer_stepaudio3] WARN: write_input_timeline failed "
                      f"{out_dir}: {type(e).__name__}: {e}")

    meta = {
        "sample_id": sample_id,
        "model": model,
        "duration_in": round(duration, 3),
        "observe_sec": round(record_sec, 3),
        "input_rate": input_rate,
        "output_rate": output_rate,
        "recorder_started_ts_local": (None if recorder_started_ts is None
                                      else round(recorder_started_ts, 6)),
        "input_stream_started_ts_local": (None if not input_chunks
                                          else input_chunks[0][1]),
        "input_stream_ended_ts_local": (None if input_end_ts is None
                                        else round(input_end_ts, 6)),
        "input_stream_started_ts_in_recorder": (
            None if (not input_chunks or recorder_started_ts is None)
            else round(input_chunks[0][1] - recorder_started_ts, 6)),
        "input_timeline_wav": ("input_timeline.wav"
                               if os.path.exists(os.path.join(out_dir, "input_timeline.wav"))
                               else None),
        "input_timeline_json": ("input_timeline.json"
                                if os.path.exists(os.path.join(out_dir, "input_timeline.json"))
                                else None),
        "received_audio_sec": round(received_bytes / 2 / output_rate, 3),
        "first_output_audio_ts_local": first_audio_ts,
        "first_output_audio_ts_in_recorder": (
            None if (first_audio_ts is None or recorder_started_ts is None)
            else round(first_audio_ts - recorder_started_ts, 6)),
        "speech_start_ms": speech_start_ms,
        "speech_stop_ms": speech_stop_ms,
        "n_responses": n_responses,
        "response_done_status": response_done_status,
        "input_transcript": input_transcript,
        "response_transcript": response_transcript,
        "thinking_text": thinking,
        "response_text": response_text,
        "errors": error_msgs,
        "wall_time_sec": round(time.time() - started, 2),
        "recorder": recorder.stats,
        "error": error_msg,
    }
    with open(os.path.join(out_dir, "infer_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    return meta


async def run(args):
    cfg = load_config(args.config)
    cfg_model = cfg["models"][args.model_key]
    cfg_runtime = cfg["runtime"]
    root = project_root_from_config(args.config)

    ds = cfg["datasets"][args.dataset]
    task_dir = os.path.join(root, ds["path"], ds["tasks"][args.task])
    out_root = os.path.join(root, cfg_runtime["results_root"], args.model_key,
                            args.dataset, args.task)

    if ds.get("label"):
        all_samples = iter_label_samples(os.path.join(root, ds["path"]),
                                         ds["label"], args.task)
    else:
        all_samples = iter_ez_samples(task_dir, args.task)
    if args.sample_id:
        all_samples = [s for s in all_samples if s[0] == args.sample_id]
    if args.limit:
        all_samples = all_samples[: args.limit]
    if not all_samples:
        raise SystemExit(f"no samples under {task_dir}")

    api_key = _expand_env(cfg_model["api_key"])

    log_root = os.path.join(root, cfg_runtime["results_root"], "logs",
                            args.model_key, args.dataset, args.task)
    os.makedirs(log_root, exist_ok=True)
    log_path = os.path.join(log_root, "errors.log")
    result_path = os.path.join(log_root, "infer_results.jsonl")

    total = len(all_samples)
    workers = args.workers or cfg_runtime.get("concurrency", 4)
    sem = asyncio.Semaphore(workers)
    print(f"[infer_stepaudio3] dataset={args.dataset} task={args.task} "
          f"samples={total} workers={workers} api_key=***")

    done = 0
    fail = 0
    quota_streak = 0
    quota_threshold = cfg_model["quota_fail_threshold"]
    stop_batch = asyncio.Event()

    async def worker(idx, uttid, wav_path):
        nonlocal done, fail, quota_streak
        if stop_batch.is_set():
            return
        out_dir = os.path.join(out_root, uttid)
        out_meta = os.path.join(out_dir, "infer_meta.json")
        if os.path.exists(out_meta) and not args.overwrite:
            print(f"[{idx}/{total}] {uttid}: skip (meta exists)")
            done += 1
            return
        os.makedirs(out_dir, exist_ok=True)
        try:
            meta = await infer_one(cfg_model, cfg_runtime, wav_path,
                                   out_dir, uttid, api_key)
            write_result_json(result_path, {"id": uttid, "ok": True, **meta})
            done += 1
            quota_streak = 0
            print(f"[{idx}/{total}] {uttid}: ok in={meta['duration_in']}s "
                  f"audio={meta['received_audio_sec']}s "
                  f"speech_start={meta['speech_start_ms']}ms resp={meta['n_responses']} "
                  f"status={meta['response_done_status']} wall={meta['wall_time_sec']}s")
        except Exception as e:
            if QuotaError.is_quota_failure(exc=e):
                quota_streak += 1
                msg = (f"[{idx}/{total}] {uttid}: QUOTA_FAIL({quota_streak}/"
                       f"{quota_threshold}) {type(e).__name__}: {str(e)[:120]}")
                print(msg)
                append_log(log_path, msg)
                fail += 1
                write_result_json(result_path, {"id": uttid, "ok": False,
                                                "quota": True,
                                                "error": f"{type(e).__name__}: {e}"})
                if quota_streak >= quota_threshold:
                    stop_batch.set()
                    msg = (f"[{idx}/{total}] {quota_streak} consecutive quota failures; "
                           f"stopping batch (completed {done}/{total}; rerun to resume)")
                    print(msg)
                    append_log(log_path, msg)
            else:
                fail += 1
                msg = f"[{idx}/{total}] {uttid}: FAIL {type(e).__name__}: {e}"
                print(msg)
                append_log(log_path, msg)
                write_result_json(result_path, {"id": uttid, "ok": False,
                                                "error": f"{type(e).__name__}: {e}"})

    tasks = []

    async def bounded(idx, uttid, wav_path):
        async with sem:
            await worker(idx, uttid, wav_path)

    for idx, (uttid, wav_path) in enumerate(all_samples, 1):
        tasks.append(asyncio.create_task(bounded(idx, uttid, wav_path)))
    await asyncio.gather(*tasks)

    suffix = " [STOPPED: quota exhausted]" if stop_batch.is_set() else ""
    print(f"done: {done}/{total} (fail={fail}){suffix}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to config.yaml")
    parser.add_argument("--model-key", default="stepaudio3",
                        help="models.* key in config")
    parser.add_argument("--dataset", required=True, help="datasets.* key in config")
    parser.add_argument("--task", required=True,
                        help="Easy-Turn task: complete/incomplete/backchannel/wait")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--workers", type=int, default=None,
                        help="worker count (default: config.runtime.concurrency)")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()