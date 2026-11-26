#!/usr/bin/env python3
"""Qwen-Audio-3.1-Realtime turn-taking inference over WebSocket.

Protocol (Realtime WebSocket):
  client -> server:
    session.update             # modalities / voice / turn_detection
    input_audio_buffer.append  # base64 PCM16, 16 kHz mono, real-time chunks
  server -> client:
    session.created / session.updated
    input_audio_buffer.speech_started / speech_stopped
    response.created / response.audio.delta / response.audio.done
    response.done (completed / cancelled / failed / incomplete)
    conversation.item.input_audio_transcription.completed
    error

Files written per sample:
  output.wav           model audio (24 kHz PCM16, wall-clock aligned recorder)
  input.wav            model input audio (16 kHz PCM16, RIFF header)
  input_timeline.json  per-chunk [audio_position, send_time]
  input_timeline.wav   input track on the output.wav timeline
  events.jsonl         all server events plus client timing markers
  infer_meta.json      session summary and timing anchors

Handshake: wait for session.updated before streaming. Reset t=0 when the session
is ready so the recorder and input stream share a timeline.

Resume: skip samples with infer_meta.json unless --overwrite is set.
Failed samples are appended to errors.log and the batch continues.

Credential rotation: models.<key>.credentials_file contains one
workspace_id<TAB or space>api_key per line. After quota_fail_threshold
consecutive quota failures, switch to the next credential and retry the current
sample. When all credentials are exhausted, stop the batch.

Usage:
    python scripts/infer_qwen_audio_realtime.py \
        --config config/smart_turn_v2.yaml \
        --dataset ez_zh --task complete \
        [--limit N] [--sample-id complete_real_001] [--overwrite]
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


class QuotaExhaustedError(Exception):
    """Quota exhaustion error; triggers credential rotation.

    Matches HTTP 401/403/429, AllocationQuota / FreeTierOnly, Arrearage, and
    error objects returned without a type field.
    """

    QUOTA_MARKERS = ("allocationquota", "arrearage", "freetieronly",
                     "insufficient_quota", "quota", "rate limit", "ratelimit",
                     "throttl")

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


def load_credentials(path: str):
    """Read a credential pool.

    Each line contains workspace_id<TAB or space>api_key. Line order is the
    rotation order. Blank lines and lines starting with # are skipped.
    """
    creds = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 2:
                raise SystemExit(
                    f"{path}:{line_no}: expected two columns "
                    f"(workspace_id api_key), got {len(parts)}: {line[:40]}...")
            creds.append({"workspace_id": parts[0], "api_key": parts[1]})
    if not creds:
        raise SystemExit(f"{path}: no valid credential lines after removing comments")
    return creds


def _expand(key: str) -> str:
    """Expand ${VAR} in config values; fail loudly if the variable is missing."""
    if key.startswith("${") and key.endswith("}"):
        var = key[2:-1]
        val = os.environ.get(var)
        if not val:
            raise SystemExit(f"environment variable {var} not set (config api_key)")
        return val
    return key


async def infer_one(cfg_model: dict, cfg_runtime: dict, credential: dict,
                    input_wav: str, out_dir: str, sample_id: str) -> dict:
    """Run one sample with a realtime WebSocket session."""
    url = cfg_model["url_template"].format(workspace_id=credential["workspace_id"])
    api_key = credential["api_key"]
    model_name = cfg_model["model"]
    voice = cfg_model["voice"]
    input_rate = cfg_model["input_rate"]
    output_rate = cfg_model["output_rate"]
    turn_detection = cfg_model["turn_detection"]
    observe_timeout = cfg_model["observe_timeout_s"]
    chunk_ms = cfg_runtime["chunk_ms"]
    tail_timeout = cfg_runtime["tail_timeout_s"]
    handshake_timeout = cfg_runtime["handshake_timeout_s"]

    pcm, duration = load_input_pcm(input_wav, input_rate)
    chunk_bytes = input_rate * chunk_ms // 1000 * 2

    write_pcm16_wav(os.path.join(out_dir, "input.wav"), pcm, input_rate)

    record_sec = duration + observe_timeout
    out_wav = os.path.join(out_dir, "output.wav")
    recorder = SynchronizedRecorder(output_rate, record_sec, out_wav)
    recorder_task = None

    started = time.time()
    received_bytes = 0
    last_audio_time = started
    first_audio_ts = None
    speech_start_ms = None
    speech_stop_ms = None
    n_responses = 0
    response_done_status = []
    response_usage = []
    input_transcript = None
    response_transcript = ""
    response_text = ""
    thinking = ""
    error_msgs = []
    error_msg = None
    session_id = None
    session_config_effective = None
    recorder_started_ts = None
    input_chunks = []          # [[audio_pos_sec, send_ts_local], ...]
    input_end_ts = None

    events_path = os.path.join(out_dir, "events.jsonl")
    open(events_path, "w", encoding="utf-8").close()

    def log_event(ev: dict, ts: float = None):
        """Append one event; ts is seconds from session start (default: now)."""
        if ts is None:
            ts = time.time() - started
        rec = {"ts_local": round(ts, 3), "event": ev}
        with open(events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    headers = {"Authorization": f"Bearer {api_key}"}
    ws_open = [False]

    try:
        async with websockets.connect(url, additional_headers=headers,
                                      max_size=64 * 1024 * 1024,
                                      open_timeout=handshake_timeout) as ws:
            pre_events = [(time.time(), {"type": "client.ws_connected"})]
            ws_open[0] = True
            session_cfg = {
                "type": "session.update",
                "session": {
                    "modalities": ["text", "audio"],
                    "voice": voice,
                    "input_audio_format": "pcm",
                    "output_audio_format": "pcm",
                    "turn_detection": dict(turn_detection),
                },
            }
            await ws.send(json.dumps(session_cfg))
            pre_events.append((time.time(), {"type": "client.session_configured"}))

            session_err = None
            session_err_code = None
            while True:
                ev = json.loads(await asyncio.wait_for(
                    ws.recv(), timeout=handshake_timeout))
                pre_events.append((time.time(), ev))
                t = ev.get("type")
                if t == "session.updated":
                    sess = ev.get("session") or {}
                    session_id = sess.get("id")
                    session_config_effective = sess
                    break
                if t == "error" or (t is None and (ev.get("code") or ev.get("message"))):
                    err = ev.get("error", {}) or {}
                    session_err = (err.get("message") or ev.get("message") or str(ev))
                    session_err_code = err.get("code") or ev.get("code")
                    break
            started = time.time()
            for t_arr, ev in pre_events:
                log_event(ev, ts=t_arr - started)
            log_event({"type": "client.session_ready"})
            if session_err is not None:
                msg = f"{session_err_code}: {session_err}" if session_err_code else session_err
                if QuotaExhaustedError.is_quota_failure(
                        message=msg, status_code=session_err_code):
                    raise QuotaExhaustedError(msg)
                raise RuntimeError(f"session.update failed: {msg}")
            last_audio_time = started
            recorder_task = asyncio.create_task(recorder.run())
            await recorder.wait_started(timeout=handshake_timeout)
            recorder_started_ts = recorder.started_wall_ts - started
            log_event({"type": "client.recorder_started"})

            async def sender():
                """Stream input in real time, then keep feeding silence.

                smart_turn / server_vad needs trailing silence as evidence to
                finish a turn and trigger inference. After the input WAV ends,
                continue appending silence at real-time pace for the observation
                window.
                """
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
                nonlocal speech_stop_ms, n_responses, input_transcript, first_audio_ts
                nonlocal response_transcript, response_text, thinking
                nonlocal session_id, session_config_effective
                async for msg in ws:
                    ev = json.loads(msg)
                    t = ev.get("type")
                    log_event(ev)
                    if t == "error" or (t is None and (ev.get("code") or ev.get("message"))):
                        # {"code":"AllocationQuota.FreeTierOnly","message":"...",...}
                        err = ev.get("error", {}) or {}
                        err_msg = (err.get("message") or ev.get("message")
                                   or str(ev))
                        code = err.get("code") or ev.get("code")
                        error_msgs.append(f"{code}: {err_msg}" if code else err_msg)
                        if QuotaExhaustedError.is_quota_failure(
                                message=f"{code} {err_msg}", status_code=code):
                            raise QuotaExhaustedError(
                                f"{code}: {err_msg}" if code else err_msg)
                    elif t == "session.updated":
                        sess = ev.get("session") or {}
                        if sess:
                            session_config_effective = sess
                            session_id = sess.get("id") or session_id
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
                        response_transcript += ev.get("delta", "")
                    elif t == "response.text.delta":
                        response_text += ev.get("delta", "")
                    elif t == "response.thinking.delta":
                        thinking += ev.get("delta", "")
                    elif t == "response.done":
                        resp = ev.get("response") or {}
                        response_done_status.append(resp.get("status"))
                        if resp.get("usage"):
                            response_usage.append(resp["usage"])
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
                print(f"[infer_qwen] WARN: write_input_timeline failed "
                      f"{out_dir}: {type(e).__name__}: {e}")

    meta = {
        "sample_id": sample_id,
        "model": model_name,
        "duration_in": round(duration, 3),
        "observe_sec": round(record_sec, 3),
        "input_rate": input_rate,
        "output_rate": output_rate,
        "session_id": session_id,
        "session_config_effective": session_config_effective,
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
        "response_usage": response_usage,
        "input_transcript": input_transcript,
        "response_transcript": response_transcript or None,
        "response_text": response_text or None,
        "thinking_text": thinking or None,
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

    ds = cfg["datasets"][args.dataset]
    root = project_root_from_config(args.config)
    task_dir = os.path.join(root, ds["path"], ds["tasks"][args.task])
    out_root = os.path.join(root, cfg["runtime"]["results_root"], args.model_key,
                            args.dataset, args.task)

    if ds.get("label"):
        all_samples = iter_label_samples(
            os.path.join(root, ds["path"]), ds["label"], args.task)
        label_mode = True
    else:
        all_samples = iter_ez_samples(task_dir, args.task)
        label_mode = False
    if args.sample_id:
        all_samples = [s for s in all_samples if s[0] == args.sample_id]
    if args.limit:
        all_samples = all_samples[: args.limit]
    if not all_samples:
        raise SystemExit(f"no samples under {task_dir}")

    creds_path = args.credentials_file or os.path.join(root, cfg_model["credentials_file"])
    credentials = load_credentials(creds_path)
    quota_threshold = cfg_model["quota_fail_threshold"]
    cred_idx = 0
    quota_streak = 0
    print(f"[infer_qwen_audio_realtime] credentials: {len(credentials)} entries "
          f"({creds_path}), quota_fail_threshold={quota_threshold}")

    log_root = os.path.join(root, cfg["runtime"]["results_root"], "logs",
                            args.model_key, args.dataset, args.task)
    os.makedirs(log_root, exist_ok=True)
    log_path = os.path.join(log_root, "errors.log")
    result_path = os.path.join(log_root, "infer_results.jsonl")
    total = len(all_samples)
    print(f"[infer_qwen_audio_realtime] dataset={args.dataset} task={args.task} samples={total}")

    def cred_tag(i: int) -> str:
        """Return a credential label with index and workspace prefix only."""
        return f"cred[{i + 1}/{len(credentials)}] {credentials[i]['workspace_id'][:8]}…"

    done = 0
    for idx, (uttid, wav_path) in enumerate(all_samples, 1):
        out_dir = os.path.join(out_root, uttid)
        out_meta = os.path.join(out_dir, "infer_meta.json")
        if os.path.exists(out_meta) and not args.overwrite:
            print(f"[{idx}/{total}] {uttid}: skip (meta exists)")
            done += 1
            continue
        os.makedirs(out_dir, exist_ok=True)

        while True:
            try:
                meta = await infer_one(cfg_model, cfg_runtime, credentials[cred_idx],
                                       wav_path, out_dir, uttid)
                write_result_json(result_path, {"id": uttid, "ok": True, **meta})
                done += 1
                quota_streak = 0
                print(
                    f"[{idx}/{total}] {uttid}: ok "
                    f"in={meta['duration_in']}s audio={meta['received_audio_sec']}s "
                    f"speech_start={meta['speech_start_ms']}ms resp={meta['n_responses']} "
                    f"status={meta['response_done_status']} wall={meta['wall_time_sec']}s"
                )
                break
            except Exception as e:
                if not QuotaExhaustedError.is_quota_failure(exc=e):
                    msg = f"[{idx}/{total}] {uttid}: FAIL {type(e).__name__}: {e}"
                    print(msg)
                    append_log(log_path, msg)
                    write_result_json(
                        result_path, {"id": uttid, "ok": False,
                                      "error": f"{type(e).__name__}: {e}"}
                    )
                    break

                quota_streak += 1
                msg = (f"[{idx}/{total}] {uttid}: QUOTA_FAIL({quota_streak}/{quota_threshold}) "
                       f"{cred_tag(cred_idx)} {type(e).__name__}: {str(e)[:120]}")
                print(msg)
                append_log(log_path, msg)
                if quota_streak < quota_threshold:
                    break

                quota_streak = 0
                if cred_idx + 1 < len(credentials):
                    cred_idx += 1
                    msg = f"[{idx}/{total}] switching credential -> {cred_tag(cred_idx)}"
                    print(msg)
                    append_log(log_path, msg)
                    continue
                print(f"[{idx}/{total}] all {len(credentials)} credentials exhausted; "
                      f"stopping batch (completed {done}/{total}; rerun to resume)")
                append_log(log_path, f"ALL_CREDENTIALS_EXHAUSTED at {uttid}")
                return

    print(f"done: {done}/{total} (fail={total - done})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to config.yaml")
    parser.add_argument("--model-key", default="qwen_audio_realtime",
                        help="models.* key in config")
    parser.add_argument("--dataset", required=True, help="datasets.* key in config")
    parser.add_argument("--task", required=True,
                        help="Easy-Turn task: complete/incomplete/backchannel/wait")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-id", default=None, help="e.g. complete_real_001")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--credentials-file", default=None,
                        help="override config credentials_file (one file per parallel run)")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
