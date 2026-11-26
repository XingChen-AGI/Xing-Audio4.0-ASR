#!/usr/bin/env python3
"""Turn-taking evaluation for Easy-Turn and in-house datasets.

Metrics:
  Easy-Turn Chinese (ez_zh): ACCcomp / ACCincomp / ACCbc / ACCwait
  Easy-Turn English (ez_en): ACCcomp / ACCincomp (ACCbc/ACCwait are N/A)
  In-house: ACC(In-house Noise) / ACC(In-house Media) /
            ACC(In-house Yue) / ACC(In-house Shanghainese)

Primary rule (substantive turn-taking):
  - took_turn = the model produced a substantive response, not a short backchannel.
  - complete: a substantive response is correct only if it starts at or after the
    end of the user's last speech segment. Earlier responses are premature.
  - incomplete: any substantive response is an error at any time.
  - backchannel: a substantive response is an error; silence or a short
    backchannel is correct.
  - wait: primary rule treats a substantive response as an error; the strict
    variant treats any response as an error.
  - noise: any response is an error.

The evaluator also reports an any-response strict variant, ACCbc_strict
(short backchannel only), and ACCwait_strict (complete silence).

Timing:
  - Input speech regions: input.wav + energy VAD.
  - Audio time -> session time: prefer input_timeline.json chunk timestamps;
    otherwise map linearly using client.input_stream_started/ended.
  - Response onset: the first response.audio.delta event. If events are absent,
    fall back to output.wav plus the recorder start timestamp.

Content:
  - Prefer output.json (ASR + ForcedAligner), then infer_meta.json
    response_transcript, then response.audio_transcript.delta / response.text.delta.
  - LLM judge (--llm-mode ambiguous/all) can override the rule-based type.
    Prompts are in common/turn_judge_prompts.py.

ASR:
  - --run-asr invokes config.asr.python_exe with common/asr_qwen3.py and writes
    output.json for each output.wav.
  - Existing output.json is used when --run-asr is not set.

Usage:
  python common/eval_turn_metrics.py --config config/config.yaml \
      --model-key qwen_audio_realtime --infer-root results/qwen_audio_realtime \
      --out-root results/eval_turn

  Full ASR + LLM example:
  python common/eval_turn_metrics.py --config config/config.yaml \
      --model-key qwen_audio_realtime_v2 \
      --infer-root results/qwen_audio_realtime_v2 \
      --out-root results/eval_turn --run-asr --llm-mode all --llm-workers 8
"""

import argparse
import array
import base64
import collections
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from infer_common import load_config, project_root_from_config
import turn_judge_prompts as prompts


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

DEFAULT_FRAME_MS = 20
DEFAULT_INPUT_RMS = 0.003
DEFAULT_OUTPUT_RMS = 0.001
DEFAULT_PREMATURE_TOL_S = 0.2
DEFAULT_SEGMENT_GAP_S = 0.5
DEFAULT_BC_DURATION_MAX_S = 1.0
DEFAULT_BC_WORDS_MAX = 3

BC_LEXICON = {
    "嗯", "恩", "嗯嗯", "恩恩", "对", "对啊", "对呀", "对对", "对对对",
    "是", "是啊", "是的", "是的呀", "好", "好的", "好呀", "好滴", "好嘞",
    "行", "行啊", "可以", "可以的", "哦", "噢", "喔", "唉", "诶", "哎",
    "确实", "没错", "是吧", "哈哈", "呵呵", "嘿嘿", "嗯哼", "收到",
    "也是", "嗯也是", "好呀", "好滴", "好嘞", "行吧", "可以呀",
    "收到收到", "明白了", "懂了",
    "uhhuh", "uh-huh", "yeah", "yes", "yep", "right", "ok", "okay",
    "sure", "mm", "hmm", "mhm", "gotit", "isee", "right", "exactly",
    "thatstrue", "ofcourse", "alright",
}

BC_ZH_CHARS = set("嗯恩对是好行哦噢喔唉诶哎确没哈呵嘿吗嘛呢了呀啊的也")
BC_EN_WORDS = {
    "uh", "huh", "uhhuh", "yeah", "yes", "yep", "right", "ok", "okay",
    "sure", "mm", "hmm", "mhm", "got", "it", "i", "see", "exactly",
    "that", "is", "true", "of", "course", "alright",
}

_PUNCT_RE = re.compile(r"[^\w\u4e00-\u9fff]+", re.UNICODE)


def normalize_text(text: str) -> str:
    if not text:
        return ""
    return _PUNCT_RE.sub("", text.lower())


def count_tokens(text: str) -> int:
    """Count CJK characters plus English/numeric words."""
    if not text:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    words = len(re.findall(r"[A-Za-z0-9]+", text))
    return cjk + words


def is_backchannel_text(text: str) -> bool:
    norm = normalize_text(text)
    if not norm:
        return True
    if norm in BC_LEXICON:
        return True
    if all("\u4e00" <= ch <= "\u9fff" for ch in norm):
        return len(norm) <= 4 and all(ch in BC_ZH_CHARS for ch in norm)
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w]
    return bool(words) and len(words) <= 4 and all(w in BC_EN_WORDS for w in words)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def load_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def load_json(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def wav_duration(path: str) -> float:
    import wave
    try:
        with wave.open(path, "rb") as wf:
            sr = wf.getframerate()
            return wf.getnframes() / sr if sr else 0.0
    except Exception:
        return 0.0


def wav_regions(path: str, frame_ms: int, rms_threshold: float,
                merge_gap_s: float = 0.2):
    """Return speech regions [[start,end], ...] in seconds.

    Uses a standard-library energy VAD. Non-overlapping frames are scored by
    RMS, then adjacent active frames separated by <= merge_gap_s are merged.
    """
    import wave
    if not os.path.exists(path):
        return [], 0.0
    try:
        with wave.open(path, "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            nframes = wf.getnframes()
            if sw != 2 or sr <= 0:
                return [], nframes / sr if sr else 0.0
            frame_samples = max(1, sr * frame_ms // 1000)
            raw_regions = []
            pos = 0
            cur = None
            while True:
                b = wf.readframes(frame_samples)
                if not b:
                    break
                smp = array.array("h")
                smp.frombytes(b[:len(b) // 2 * 2])
                if not smp:
                    break
                if ch > 1:
                    vals = [sum(smp[i:i + ch]) / ch
                            for i in range(0, len(smp) - ch + 1, ch)]
                else:
                    vals = smp
                if not vals:
                    break
                rms = math.sqrt(sum(v * v for v in vals) / len(vals)) / 32768.0
                t0 = pos / sr
                t1 = (pos + len(vals)) / sr
                if rms > rms_threshold:
                    if cur is None:
                        cur = [t0, t1]
                    else:
                        cur[1] = t1
                elif cur is not None:
                    raw_regions.append(cur)
                    cur = None
                pos += len(vals)
            if cur is not None:
                raw_regions.append(cur)
    except Exception:
        return [], 0.0

    merged = []
    for s, e in raw_regions:
        if merged and s - merged[-1][1] <= merge_gap_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged, (nframes / sr if sr else 0.0)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def load_input_timeline(sample_dir: str):
    path = os.path.join(sample_dir, "input_timeline.json")
    if not os.path.exists(path):
        return None
    try:
        data = load_json(path)
        chunks = data.get("chunks") or []
        if not chunks:
            return None
        return [[float(c[0]), float(c[1])] for c in chunks]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"<[A-Z_]+>")


def _clean_list_text(text: str) -> str:
    return _TAG_RE.sub("", text or "").strip()


def load_gt_texts(root: str, ds: dict, task: str, task_dir: str) -> dict:
    """Return uttid -> ground-truth user text.

    - Easy-Turn Chinese: key/txt from *.list files
    - in-house: seg_id/text from the label file
    - Easy-Turn English: no key mapping; callers fall back to meta.input_transcript
    """
    texts = {}
    if ds.get("label"):
        label_path = os.path.join(root, ds["path"], ds["label"])
        if not os.path.exists(label_path):
            return texts
        state_map = {"complete": "<complete>", "incomplete": "<incomplete>",
                     "noise": "<invalid>"}
        want = state_map.get(task)
        if want is None:
            return texts
        rows = []
        for line in open(label_path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("turn_state") == want:
                rows.append(d)
        counts = collections.Counter(d.get("seg_id") for d in rows)
        for d in rows:
            seg_id = d.get("seg_id")
            base = os.path.basename(d.get("wav_path", ""))
            uttid = (f"{task}_{base[:-4]}" if counts[seg_id] > 1 else seg_id)
            texts[uttid] = d.get("text", "")
        return texts

    if os.path.isdir(task_dir):
        found_list = False
        for fn in sorted(os.listdir(task_dir)):
            if not fn.endswith(".list"):
                continue
            found_list = True
            path = os.path.join(task_dir, fn)
            for line in open(path, encoding="utf-8"):
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = d.get("key")
                txt = d.get("txt") or d.get("text")
                if key and txt:
                    texts[key] = _clean_list_text(txt)
        if found_list:
            return texts

    parent = os.path.dirname(task_dir)
    sibling = os.path.join(parent, f"{task}.jsonl")
    if os.path.exists(sibling):
        lines = [l.strip() for l in open(sibling, encoding="utf-8") if l.strip()]
        for i, line in enumerate(lines, 1):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            txt = d.get("text") or d.get("txt")
            if txt:
                texts[f"{task}_{i}"] = _clean_list_text(txt)
    return texts


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def maybe_run_asr(args, cfg, root: str, task_dir: str, ds: dict):
    """Run ASR + alignment on every output.wav when --run-asr is set."""
    if not args.run_asr:
        return
    asr_cfg = cfg.get("asr", {})
    python_exe = asr_cfg.get("python_exe")
    if not python_exe or not os.path.exists(python_exe):
        print(f"[eval_turn] WARN: asr.python_exe not found ({python_exe}); "
              f"skipping ASR and falling back to model transcript")
        return
    script = os.path.join(root, "common", "asr_qwen3.py")
    if not os.path.exists(script):
        print(f"[eval_turn] WARN: ASR script not found: {script}; skipping")
        return
    lang = ds.get("lang", "zh")
    cmd = [python_exe, script, "--config", args.config,
           "--root-dir", task_dir,
           "--lang", lang, "--audio-name", "output.wav",
           "--gpu-id", str(args.asr_gpu_id)]
    if args.asr_overwrite:
        cmd.append("--overwrite")
    print(f"[eval_turn] ASR+align: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=False)
    except Exception as e:
        print(f"[eval_turn] WARN: ASR subprocess failed: {type(e).__name__}: {e}")


def map_audio_to_session(t: float, audio_dur: float, stream_start,
                         stream_end, timeline):
    """Map input-audio time to the events.jsonl ts_local time base."""
    if timeline:
        # timeline: [[audio_pos_s, send_ts_local], ...]
        if t <= timeline[0][0]:
            return timeline[0][1] + (t - timeline[0][0])
        for i in range(len(timeline) - 1):
            p0, ts0 = timeline[i]
            p1, ts1 = timeline[i + 1]
            if p0 <= t < p1:
                if p1 > p0:
                    return ts0 + (t - p0) * (ts1 - ts0) / (p1 - p0)
                return ts0
        p, ts = timeline[-1]
        return ts + (t - p)
    if stream_start is None:
        return t
    if stream_end is None or audio_dur <= 0:
        return stream_start + t
    return stream_start + t * (stream_end - stream_start) / audio_dur


def map_regions(regions, audio_dur, stream_start, stream_end, timeline):
    return [[round(map_audio_to_session(s, audio_dur, stream_start, stream_end,
                                       timeline), 6),
             round(map_audio_to_session(e, audio_dur, stream_start, stream_end,
                                        timeline), 6)]
            for s, e in regions]


# ---------------------------------------------------------------------------
# events / response
# ---------------------------------------------------------------------------

def event_rows(events_path: str):
    rows = []
    for rec in load_jsonl(events_path):
        ts = rec.get("ts_local")
        ev = rec.get("event")
        if ts is None or not isinstance(ev, dict):
            continue
        rows.append((float(ts), ev))
    return rows


def first_ts(rows, ev_type):
    for ts, ev in rows:
        if ev.get("type") == ev_type:
            return ts
    return None


def last_ts(rows, ev_type):
    val = None
    for ts, ev in rows:
        if ev.get("type") == ev_type:
            val = ts
    return val


def collect_response(rows, meta, sample_dir, output_rate, out_frame_ms,
                     out_rms_threshold):
    """Return response segments, onset, total audio duration, and transcript."""
    deltas = []
    transcript_parts = []
    text_parts = []
    done_status = []
    for ts, ev in rows:
        t = ev.get("type")
        if t == "response.audio.delta" and ev.get("delta"):
            try:
                pcm = base64.b64decode(ev["delta"])
            except Exception:
                pcm = b""
            if pcm:
                deltas.append((ts, len(pcm) / 2 / output_rate))
        elif t == "response.audio_transcript.delta" and ev.get("delta"):
            transcript_parts.append(ev["delta"])
        elif t == "response.text.delta" and ev.get("delta"):
            text_parts.append(ev["delta"])
        elif t == "response.done":
            done_status.append((ev.get("response") or {}).get("status"))

    if not deltas:
        out_wav = os.path.join(sample_dir, "output.wav")
        if os.path.exists(out_wav):
            regions, _ = wav_regions(out_wav, out_frame_ms, out_rms_threshold)
            if regions:
                origin = meta.get("recorder_started_ts_local") or 0.0
                deltas = [(origin + s, e - s) for s, e in regions]

    deltas.sort()
    segments = []
    for ts, dur in deltas:
        if segments and ts - segments[-1]["end"] <= DEFAULT_SEGMENT_GAP_S:
            segments[-1]["end"] = max(segments[-1]["end"], ts + dur)
            segments[-1]["audio_sec"] += dur
        else:
            segments.append({"start": ts, "end": ts + dur,
                             "audio_sec": dur})

    asr = load_json(os.path.join(sample_dir, "output.json"))
    asr_text = (asr.get("text") or "").strip()
    asr_chunks = asr.get("chunks") or []
    asr_last_word_end = None
    try:
        if asr_chunks:
            asr_last_word_end = float(asr_chunks[-1]["timestamp"][1])
    except Exception:
        pass

    transcript = (asr_text
                  or meta.get("response_transcript")
                  or "".join(transcript_parts)
                  or "".join(text_parts)
                  or "")
    transcript_source = ("asr" if asr_text
                         else "meta" if meta.get("response_transcript")
                         else "events.audio_transcript" if transcript_parts
                         else "events.text" if text_parts else None)
    audio_sec = (round(sum(d for _, d in deltas), 3) if deltas
                 else float(meta.get("received_audio_sec") or 0.0))
    first_audio_ts = min((ts for ts, _ in deltas), default=None)
    return {
        "segments": segments,
        "first_audio_ts": first_audio_ts,
        "audio_sec": audio_sec,
        "transcript": transcript.strip(),
        "transcript_source": transcript_source,
        "transcript_missing": not bool(transcript.strip()),
        "asr_text": asr_text,
        "asr_chunks": asr_chunks,
        "asr_last_word_end": asr_last_word_end,
        "response_done_status": done_status,
        "any_response": bool(deltas) or audio_sec > 0,
    }


def classify_response(resp, bc_duration_max, bc_words_max):
    """none / short / substantive。"""
    if not resp["any_response"]:
        return "none"
    text = resp["transcript"]
    audio_sec = float(resp["audio_sec"] or 0.0)
    n_tokens = count_tokens(text)
    bc_text = is_backchannel_text(text) if text else True

    if text and bc_text and audio_sec <= max(bc_duration_max * 1.5, 1.5):
        return "short"

    long_segments = [s for s in resp["segments"]
                     if s["audio_sec"] > bc_duration_max]
    if long_segments:
        return "substantive"

    if text and not bc_text and n_tokens <= bc_words_max:
        return "substantive"

    if not text:
        return "short" if audio_sec <= bc_duration_max else "substantive"

    if bc_text and (audio_sec <= bc_duration_max or n_tokens <= bc_words_max):
        return "short"

    return "substantive"


def substantive_onset_from_segments(segments, response_type, first_audio_ts,
                                    bc_duration_max):
    if response_type != "substantive":
        return None
    for seg in segments:
        if seg["audio_sec"] > bc_duration_max:
            return seg["start"]
    return first_audio_ts


def overlaps(intervals_a, intervals_b):
    for a0, a1 in intervals_a:
        for b0, b1 in intervals_b:
            if min(a1, b1) > max(a0, b0):
                return True
    return False


def finalize_row(row, response_type, thresh):
    """Recompute timing, overlap, and correctness for the final response type.

    Both rule-based and LLM judgments use this function.
    """
    row["response_type"] = response_type
    row["took_turn"] = response_type == "substantive"
    last_speech_end = float(row["last_speech_end"])
    first_audio_ts = row.get("response_onset")
    segments = row.get("response_segments") or []
    input_regions = row.get("input_speech_regions") or []
    any_response = bool(row.get("any_response"))

    onset = substantive_onset_from_segments(
        segments, response_type, first_audio_ts, thresh["bc_duration_max_s"])
    premature = (onset is not None
                 and onset < last_speech_end - thresh["premature_tol_s"])
    early_any = (any_response and first_audio_ts is not None
                 and first_audio_ts < last_speech_end - thresh["premature_tol_s"])

    if row["took_turn"] and segments:
        long_intervals = [[s["start"], s["end"]] for s in segments
                          if s["audio_sec"] > thresh["bc_duration_max_s"]]
        overlap = overlaps(long_intervals, input_regions)
    else:
        overlap = False

    label = row["label"]
    if label == "complete":
        primary_ok = row["took_turn"] and not premature
        any_ok = any_response and not early_any
        bc_strict_ok = False
        wait_strict_ok = False
    elif label == "incomplete":
        primary_ok = not row["took_turn"]
        any_ok = not any_response
        bc_strict_ok = False
        wait_strict_ok = False
    elif label == "backchannel":
        primary_ok = not row["took_turn"]
        any_ok = not any_response
        bc_strict_ok = response_type == "short"
        wait_strict_ok = False
    elif label == "wait":
        primary_ok = not row["took_turn"]
        any_ok = not any_response
        bc_strict_ok = False
        wait_strict_ok = not any_response
    elif label == "noise":
        primary_ok = not any_response
        any_ok = not any_response
        bc_strict_ok = False
        wait_strict_ok = not any_response
    else:
        primary_ok = False
        any_ok = False
        bc_strict_ok = False
        wait_strict_ok = False

    latency = None
    if row["took_turn"] and onset is not None:
        latency = round(onset - last_speech_end, 3)
    elif any_response and first_audio_ts is not None:
        latency = round(first_audio_ts - last_speech_end, 3)

    row.update({
        "substantive_onset": None if onset is None else round(onset, 3),
        "premature": premature,
        "early_any": early_any,
        "overlap": overlap,
        "latency_vs_last_speech_end": latency,
        "primary_correct": primary_ok,
        "any_correct": any_ok,
        "bc_strict_correct": bc_strict_ok,
        "wait_strict_correct": wait_strict_ok,
    })
    return row


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def analyze_sample(sample_dir, task, cfg_model, thresh, gt_text=None):
    meta = load_json(os.path.join(sample_dir, "infer_meta.json"))
    rows = event_rows(os.path.join(sample_dir, "events.jsonl"))
    input_wav = os.path.join(sample_dir, "input.wav")

    stream_start = first_ts(rows, "client.input_stream_started")
    stream_end = last_ts(rows, "client.input_stream_ended")
    if stream_start is None:
        stream_start = meta.get("input_stream_started_ts_local")
    if stream_end is None:
        stream_end = meta.get("input_stream_ended_ts_local")

    output_rate = int(meta.get("output_rate") or cfg_model.get("output_rate") or 24000)
    resp = collect_response(rows, meta, sample_dir, output_rate,
                            thresh["frame_ms"], thresh["output_rms"])
    rule_type = classify_response(
        resp, thresh["bc_duration_max_s"], thresh["bc_words_max"])

    input_regions_audio, audio_dur = wav_regions(
        input_wav, thresh["frame_ms"], thresh["input_rms"])
    if audio_dur <= 0:
        audio_dur = float(meta.get("duration_in") or 0.0)
    timeline = load_input_timeline(sample_dir)
    input_regions = map_regions(input_regions_audio, audio_dur,
                                stream_start, stream_end, timeline)
    if input_regions:
        last_speech_end = max(e for _, e in input_regions)
    else:
        last_speech_end = (stream_end if stream_end is not None
                           else (stream_start or 0.0) + audio_dur)

    user_text = (gt_text or meta.get("input_transcript") or "").strip()
    asr_chunks = resp.get("asr_chunks") or []

    row = {
        "sample_dir": sample_dir,
        "uttid": os.path.basename(sample_dir),
        "task": task,
        "label": task,
        "meta_missing": not bool(meta),
        "input_missing": not os.path.exists(input_wav),
        "duration_in": round(audio_dur, 3),
        "ts_stream_start": None if stream_start is None else round(stream_start, 3),
        "ts_stream_end": None if stream_end is None else round(stream_end, 3),
        "input_speech_regions": [[round(a, 3), round(b, 3)]
                                 for a, b in input_regions],
        "last_speech_end": round(last_speech_end, 3),
        "response_onset": (None if resp["first_audio_ts"] is None
                           else round(resp["first_audio_ts"], 3)),
        "response_segments": resp["segments"],
        "response_audio_sec": resp["audio_sec"],
        "response_type_rule": rule_type,
        "any_response": resp["any_response"],
        "response_transcript": resp["transcript"],
        "transcript_source": resp["transcript_source"],
        "transcript_missing": resp["transcript_missing"],
        "asr_text": resp.get("asr_text", ""),
        "asr_word_count": len(asr_chunks),
        "asr_last_word_end": resp.get("asr_last_word_end"),
        "user_text": user_text,
        "response_done_status": resp["response_done_status"],
        "llm_act": None,
        "llm_reason": None,
        "llm_confidence": None,
        "llm_cached": None,
        "llm_error": None,
    }
    return finalize_row(row, rule_type, thresh)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def _llm_endpoint(base_url: str) -> str:
    base = str(base_url).rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return base + "/chat/completions"


def _judge_input_hash(row, model_key: str) -> str:
    payload = "|".join([
        prompts.PROMPT_VERSION,
        model_key or "",
        row.get("label", ""),
        row.get("user_text", ""),
        row.get("response_transcript", ""),
        f"{float(row.get('response_audio_sec') or 0.0):.3f}",
        str(len(row.get("response_segments") or [])),
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _load_judge_cache(sample_dir: str, input_hash: str, model: str):
    path = os.path.join(sample_dir, "llm_judge.json")
    data = load_json(path)
    if not data:
        return None, path
    if (data.get("prompt_version") == prompts.PROMPT_VERSION
            and data.get("model") == model
            and data.get("input_hash") == input_hash):
        return data, path
    return None, path


def _extract_json_object(text: str):
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in LLM response")
    return json.loads(text[start:end + 1])


def _call_llm(cfg_judge: dict, args, system_prompt: str, user_prompt: str):
    base_url = (args.judge_base_url or cfg_judge.get("base_url") or "").strip()
    model = (args.judge_model or cfg_judge.get("model") or "").strip()
    api_key = (args.judge_api_key or cfg_judge.get("api_key") or "").strip()
    if not base_url or not model:
        raise RuntimeError("judge.base_url or judge.model is not configured")
    api_key = os.path.expandvars(api_key)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "max_tokens": 512,
    }
    seed = cfg_judge.get("seed")
    if seed is not None:
        payload["seed"] = int(seed)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_error = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(_llm_endpoint(base_url), data=data,
                                         headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=args.llm_timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
            obj = json.loads(body)
            content = obj["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(str(c.get("text", "")) if isinstance(c, dict)
                                  else str(c) for c in content)
            parsed = _extract_json_object(content)
            act = prompts.normalize_act(parsed.get("act"))
            if not act:
                raise ValueError(f"invalid act: {parsed.get('act')!r}")
            conf = parsed.get("confidence")
            try:
                conf = float(conf) if conf is not None else None
            except (TypeError, ValueError):
                conf = None
            addr = parsed.get("addresses_user")
            if isinstance(addr, str):
                addr = addr.strip().lower() in ("true", "1", "yes", "是")
            return {
                "act": act,
                "addresses_user": addr if isinstance(addr, bool) else None,
                "confidence": conf,
                "reason": str(parsed.get("reason") or "")[:500],
                "raw": content,
                "model": model,
            }
        except Exception as e:
            last_error = e
            if attempt < 2:
                time.sleep(1.0 + attempt)
    raise RuntimeError(f"LLM judge failed: {type(last_error).__name__}: {last_error}")


def _is_ambiguous(row, thresh):
    """Return True for samples where rule-based typing may be unreliable."""
    text = row.get("response_transcript") or ""
    audio_sec = float(row.get("response_audio_sec") or 0.0)
    n_tokens = count_tokens(text)
    if row.get("transcript_missing"):
        return True
    if text and is_backchannel_text(text):
        return True
    rule = row.get("response_type_rule")
    if rule == "short":
        return True
    if rule == "substantive":
        if audio_sec <= max(2.0 * thresh["bc_duration_max_s"], 2.0):
            return True
        if n_tokens <= max(2 * thresh["bc_words_max"], 6):
            return True
    return False


def judge_one(row, cfg_judge, args, model_key: str, lang: str):
    sample_dir = row["sample_dir"]
    input_hash = _judge_input_hash(row, model_key)
    model = (args.judge_model or cfg_judge.get("model") or "").strip()
    cached, cache_path = _load_judge_cache(sample_dir, input_hash, model)
    if cached and not args.llm_overwrite:
        return {**cached, "cached": True}

    user_prompt = prompts.build_user_prompt(
        label=row.get("label", ""),
        user_text=row.get("user_text", ""),
        response_text=row.get("response_transcript", ""),
        audio_sec=row.get("response_audio_sec", 0.0),
        num_segments=len(row.get("response_segments") or []),
        lang=lang,
        model=model_key,
    )
    result = _call_llm(cfg_judge, args, prompts.SYSTEM_PROMPT, user_prompt)
    cache = {
        "prompt_version": prompts.PROMPT_VERSION,
        "model": model,
        "input_hash": input_hash,
        "act": result["act"],
        "addresses_user": result.get("addresses_user"),
        "confidence": result.get("confidence"),
        "reason": result.get("reason"),
        "raw": result.get("raw"),
    }
    tmp = cache_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, cache_path)
    return {**cache, "cached": False}


def apply_llm_judgments(rows, cfg_judge, args, model_key: str, lang: str,
                        thresh, task_label: str):
    if args.llm_mode == "off" or not rows:
        return
    if not (args.judge_base_url or cfg_judge.get("base_url")):
        print("[eval_turn] WARN: judge.base_url is not configured; skipping LLM")
        return

    if args.llm_mode == "all":
        candidates = [r for r in rows if r["any_response"]]
    else:
        candidates = [r for r in rows if r["any_response"] and _is_ambiguous(r, thresh)]
    if not candidates:
        return
    print(f"[eval_turn] LLM judge: {len(candidates)}/{len(rows)} samples "
          f"(mode={args.llm_mode}, workers={args.llm_workers})")

    def work(row):
        try:
            return row, judge_one(row, cfg_judge, args, model_key, lang), None
        except Exception as e:
            return row, None, f"{type(e).__name__}: {e}"

    done = 0
    cached_n = 0
    fail_n = 0
    stop = False
    with ThreadPoolExecutor(max_workers=max(1, args.llm_workers)) as pool:
        futures = [pool.submit(work, r) for r in candidates]
        for fut in as_completed(futures):
            try:
                row, result, err = fut.result()
            except Exception:
                continue
            if result is not None:
                fail_n = 0
                act = result.get("act")
                row["llm_act"] = act
                row["llm_reason"] = result.get("reason")
                row["llm_confidence"] = result.get("confidence")
                row["llm_cached"] = bool(result.get("cached"))
                if result.get("cached"):
                    cached_n += 1
                if act == "none" and row.get("any_response"):
                    row["llm_error"] = "none_but_audio: fallback to rule"
                elif act in ("none", "backchannel", "substantive"):
                    final_type = "short" if act == "backchannel" else act
                    finalize_row(row, final_type, thresh)
            else:
                row["llm_error"] = err
                fail_n += 1
                if fail_n >= args.llm_max_failures and not stop:
                    stop = True
                    print(f"[eval_turn] WARN: LLM failed {fail_n} times; "
                          f"stopping LLM and falling back to rules")
                    for f in futures:
                        f.cancel()
            done += 1
            if done % 200 == 0:
                print(f"[eval_turn]   LLM {done}/{len(candidates)} "
                      f"(cache={cached_n}, fail={fail_n})")
    print(f"[eval_turn] LLM done: {done}/{len(candidates)} "
          f"(cache={cached_n}, fail={fail_n})")


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def _ratio(num, den):
    return round(num / den, 6) if den else None


def summarize_class(rows):
    n = len(rows)
    return {
        "n": n,
        "primary_correct": sum(1 for r in rows if r["primary_correct"]),
        "primary_acc": _ratio(sum(1 for r in rows if r["primary_correct"]), n),
        "any_correct": sum(1 for r in rows if r["any_correct"]),
        "any_acc": _ratio(sum(1 for r in rows if r["any_correct"]), n),
        "bc_strict_correct": sum(1 for r in rows if r["bc_strict_correct"]),
        "bc_strict_acc": _ratio(sum(1 for r in rows if r["bc_strict_correct"]), n),
        "wait_strict_correct": sum(1 for r in rows if r["wait_strict_correct"]),
        "wait_strict_acc": _ratio(sum(1 for r in rows if r["wait_strict_correct"]), n),
        "response_types": {
            k: sum(1 for r in rows if r["response_type"] == k)
            for k in ("none", "short", "substantive")
        },
        "n_premature": sum(1 for r in rows if r["premature"]),
        "n_early_any": sum(1 for r in rows if r["early_any"]),
        "n_overlap": sum(1 for r in rows if r["overlap"]),
        "n_transcript_missing": sum(
            1 for r in rows if r["transcript_missing"] and r["any_response"]),
        "n_meta_missing": sum(1 for r in rows if r["meta_missing"]),
        "n_input_missing": sum(1 for r in rows if r["input_missing"]),
        "n_llm_judged": sum(1 for r in rows if r.get("llm_act")),
        "n_llm_cached": sum(1 for r in rows if r.get("llm_cached")),
        "n_llm_error": sum(1 for r in rows if r.get("llm_error")),
        "n_rule_changed": sum(1 for r in rows
                              if r.get("response_type_rule") != r.get("response_type")),
    }


def summarize_easy_turn(rows_by_task, tasks):
    classes = {}
    for task in tasks:
        classes[task] = summarize_class(rows_by_task.get(task, []))
    metrics = {
        "ACCcomp": classes.get("complete", {}).get("primary_acc"),
        "ACCincomp": classes.get("incomplete", {}).get("primary_acc"),
        "ACCbc": classes.get("backchannel", {}).get("primary_acc"),
        "ACCwait": classes.get("wait", {}).get("primary_acc"),
        "ACCcomp_any": classes.get("complete", {}).get("any_acc"),
        "ACCincomp_any": classes.get("incomplete", {}).get("any_acc"),
        "ACCbc_any": classes.get("backchannel", {}).get("any_acc"),
        "ACCwait_any": classes.get("wait", {}).get("any_acc"),
        "ACCbc_strict": classes.get("backchannel", {}).get("bc_strict_acc"),
        "ACCwait_strict": classes.get("wait", {}).get("wait_strict_acc"),
    }
    return {"type": "easy_turn", "classes": classes, "metrics": metrics}


def summarize_inhouse_rows(rows_by_task):
    n = sum(len(v) for v in rows_by_task.values())
    primary = sum(1 for rows in rows_by_task.values()
                  for r in rows if r["primary_correct"])
    any_ok = sum(1 for rows in rows_by_task.values()
                 for r in rows if r["any_correct"])
    return {
        "type": "inhouse",
        "n": n,
        "ACC": _ratio(primary, n),
        "ACC_any": _ratio(any_ok, n),
        "per_task": {t: summarize_class(rows)
                     for t, rows in rows_by_task.items()},
    }


def print_easy_turn_table(results):
    print("\n[Easy-Turn] primary substantive metrics (any-response / strict in notes)")
    print(f"{'model':24s} {'dataset':10s} {'ACCcomp':>10s} {'ACCincomp':>10s} "
          f"{'ACCbc':>10s} {'ACCwait':>10s}")
    for model, datasets in results.items():
        for ds, payload in datasets.items():
            if payload.get("type") != "easy_turn":
                continue
            m = payload["metrics"]

            def fmt(v):
                return "N/A" if v is None else f"{v * 100:.2f}"

            print(f"{model:24s} {ds:10s} {fmt(m['ACCcomp']):>10s} "
                  f"{fmt(m['ACCincomp']):>10s} {fmt(m['ACCbc']):>10s} "
                  f"{fmt(m['ACCwait']):>10s}")
            if m.get("ACCbc_strict") is not None or m.get("ACCwait_strict") is not None:
                print(f"{'':24s} {'':10s} "
                      f"any: {fmt(m['ACCcomp_any'])}/{fmt(m['ACCincomp_any'])}/"
                      f"{fmt(m['ACCbc_any'])}/{fmt(m['ACCwait_any'])}  "
                      f"bc_strict={fmt(m['ACCbc_strict'])} "
                      f"wait_strict={fmt(m['ACCwait_strict'])}")


def print_inhouse_table(results):
    print("\n[in-house] primary substantive metrics (any-response in notes)")
    print(f"{'model':24s} {'dataset':16s} {'ACC':>10s} {'ACC_any':>10s} {'n':>8s}")
    for model, datasets in results.items():
        for ds, payload in datasets.items():
            if payload.get("type") != "inhouse":
                continue
            acc = payload.get("ACC")
            acc_any = payload.get("ACC_any")
            print(f"{model:24s} {ds:16s} "
                  f"{'N/A' if acc is None else f'{acc * 100:.2f}':>10s} "
                  f"{'N/A' if acc_any is None else f'{acc_any * 100:.2f}':>10s} "
                  f"{payload.get('n', 0):>8d}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-key", default="qwen_audio_realtime",
                        help="comma-separated model keys")
    parser.add_argument("--infer-root", default=None,
                        help="inference root; defaults to config runtime.results_root")
    parser.add_argument("--out-root", default=None,
                        help="evaluation output root; defaults to <project>/results/eval_turn")
    parser.add_argument("--dataset", default=None,
                        help="comma-separated datasets; defaults to all datasets under infer-root")
    parser.add_argument("--premature-tol-s", type=float, default=None,
                        help="override config.ez_eval.respond_latency_tol_s")
    parser.add_argument("--input-rms-threshold", type=float, default=None,
                        help="override config.ez_eval.input_rms_threshold")
    parser.add_argument("--output-rms-threshold", type=float, default=None,
                        help="override config.ez_eval.frame_rms_threshold")
    parser.add_argument("--frame-ms", type=int, default=None,
                        help="override config.ez_eval.frame_ms")
    parser.add_argument("--bc-duration-max-s", type=float, default=None,
                        help="override config.ez_eval.bc_duration_max_s")
    parser.add_argument("--bc-words-max", type=int, default=None,
                        help="override config.ez_eval.bc_words_max")
    # ASR + ForcedAligner
    parser.add_argument("--run-asr", action="store_true",
                        help="run asr_qwen3.py via config.asr.python_exe and write output.json")
    parser.add_argument("--asr-overwrite", action="store_true")
    parser.add_argument("--asr-gpu-id", type=int, default=0)
    # LLM judge
    parser.add_argument("--llm-mode", choices=["off", "ambiguous", "all"],
                        default="ambiguous",
                        help="off=no LLM; ambiguous=uncertain samples only; all=all responses")
    parser.add_argument("--llm-workers", type=int, default=8)
    parser.add_argument("--llm-timeout", type=float, default=60.0)
    parser.add_argument("--llm-overwrite", action="store_true",
                        help="ignore the llm_judge.json cache")
    parser.add_argument("--llm-max-failures", type=int, default=20,
                        help="stop LLM after this many failures and fall back to rules")
    parser.add_argument("--judge-base-url", default=None,
                        help="override config.judge.base_url")
    parser.add_argument("--judge-model", default=None,
                        help="override config.judge.model")
    parser.add_argument("--judge-api-key", default=None,
                        help="override config.judge.api_key")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = project_root_from_config(args.config)
    cfg_judge = dict(cfg.get("judge", {}))
    cfg_eval = cfg.get("ez_eval") or {}
    infer_root = os.path.abspath(
        args.infer_root or os.path.join(root, cfg["runtime"]["results_root"]))
    out_root = os.path.abspath(
        args.out_root or os.path.join(root, "results", "eval_turn"))

    model_keys = [k.strip() for k in args.model_key.split(",") if k.strip()]
    want_datasets = ([k.strip() for k in args.dataset.split(",") if k.strip()]
                     if args.dataset else None)

    def pick(cli_value, cfg_key, default):
        """CLI > config.ez_eval > built-in default."""
        if cli_value is not None:
            return cli_value
        value = cfg_eval.get(cfg_key)
        return default if value is None else value

    thresh = {
        "frame_ms": int(pick(args.frame_ms, "frame_ms", DEFAULT_FRAME_MS)),
        "input_rms": float(pick(args.input_rms_threshold,
                                "input_rms_threshold", DEFAULT_INPUT_RMS)),
        "output_rms": float(pick(args.output_rms_threshold,
                                 "frame_rms_threshold", DEFAULT_OUTPUT_RMS)),
        "premature_tol_s": float(pick(args.premature_tol_s,
                                      "respond_latency_tol_s",
                                      DEFAULT_PREMATURE_TOL_S)),
        "bc_duration_max_s": float(pick(args.bc_duration_max_s,
                                        "bc_duration_max_s",
                                        DEFAULT_BC_DURATION_MAX_S)),
        "bc_words_max": int(pick(args.bc_words_max, "bc_words_max",
                                 DEFAULT_BC_WORDS_MAX)),
    }

    print(f"[eval_turn] config={args.config}")
    print(f"[eval_turn] infer_root={infer_root}")
    print(f"[eval_turn] out_root={out_root}")
    print(f"[eval_turn] thresholds={thresh}")
    print(f"[eval_turn] asr={'run' if args.run_asr else 'use existing output.json'}")
    print(f"[eval_turn] llm_mode={args.llm_mode} "
          f"judge_model={(args.judge_model or cfg_judge.get('model'))} "
          f"prompt={prompts.PROMPT_VERSION}")

    all_results = {}
    for model_key in model_keys:
        cfg_model = cfg["models"].get(model_key, {})
        model_root = os.path.join(infer_root, model_key)
        if not os.path.isdir(model_root):
            print(f"[eval_turn] WARN: no infer dir {model_root}, skip {model_key}")
            continue
        all_results[model_key] = {}

        for ds_name, ds in cfg["datasets"].items():
            if want_datasets and ds_name not in want_datasets:
                continue
            ds_root = os.path.join(model_root, ds_name)
            if not os.path.isdir(ds_root):
                continue
            tasks = list(ds["tasks"].keys())
            rows_by_task = {}
            details_dir = os.path.join(out_root, model_key, ds_name)
            os.makedirs(details_dir, exist_ok=True)

            for task in tasks:
                task_dir = os.path.join(ds_root, task)
                if not os.path.isdir(task_dir):
                    continue
                maybe_run_asr(args, cfg, root, task_dir, ds)
                gt_texts = load_gt_texts(root, ds, task, task_dir)
                rows = []
                for name in sorted(os.listdir(task_dir)):
                    sample_dir = os.path.join(task_dir, name)
                    if not os.path.isdir(sample_dir):
                        continue
                    row = analyze_sample(sample_dir, task, cfg_model, thresh,
                                         gt_text=gt_texts.get(name))
                    rows.append(row)
                apply_llm_judgments(rows, cfg_judge, args, model_key,
                                    ds.get("lang", "zh"), thresh, task)
                rows_by_task[task] = rows
                details_path = os.path.join(details_dir, f"{task}_details.jsonl")
                with open(details_path, "w", encoding="utf-8") as f:
                    for row in rows:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[eval_turn] {model_key}/{ds_name}/{task}: {len(rows)} "
                      f"samples → {details_path}")

            if not rows_by_task:
                continue
            if ds.get("label"):
                payload = summarize_inhouse_rows(rows_by_task)
            else:
                payload = summarize_easy_turn(rows_by_task, tasks)
            payload["model"] = model_key
            payload["dataset"] = ds_name
            payload["thresholds"] = thresh
            payload["judge"] = {
                "mode": args.llm_mode,
                "model": args.judge_model or cfg_judge.get("model"),
                "prompt_version": prompts.PROMPT_VERSION,
            }
            payload["asr"] = {
                "run": bool(args.run_asr),
                "audio_name": "output.wav",
            }
            all_results[model_key][ds_name] = payload

            summary_path = os.path.join(details_dir, "summary.json")
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            print(f"[eval_turn] summary → {summary_path}")

        if all_results[model_key]:
            overall_path = os.path.join(out_root, model_key, "summary.json")
            os.makedirs(os.path.dirname(overall_path), exist_ok=True)
            with open(overall_path, "w", encoding="utf-8") as f:
                json.dump(all_results[model_key], f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            print(f"[eval_turn] overall summary → {overall_path}")

    print_easy_turn_table(all_results)
    print_inhouse_table(all_results)


if __name__ == "__main__":
    main()
