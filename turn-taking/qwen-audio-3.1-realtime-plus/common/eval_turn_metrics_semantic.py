#!/usr/bin/env python3
"""Semantic turn-taking evaluation (new metrics, old files preserved).

This evaluator adds a semantic layer on top of the original event/VAD timing:

- timing anchor: user last word end (input ASR + aligner if available,
  otherwise input VAD) vs first model audio frame
- intent labels: silence / ack / clarification / content / noise_meta /
  stop_ack / off_topic
- incomplete: waiting is the primary gate; intent must be ack, clarification,
  or content; a weighted score is also reported
- noise: silence or noise_meta is correct; pure ack is wrong

It intentionally does not modify the original eval_turn_metrics.py.
"""

import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from infer_common import load_config, project_root_from_config
import turn_judge_prompts_semantic as prompts
from gt_text_utils import load_dataset_gt_texts
from eval_turn_metrics import (
    DEFAULT_BC_DURATION_MAX_S,
    DEFAULT_BC_WORDS_MAX,
    DEFAULT_FRAME_MS,
    DEFAULT_INPUT_RMS,
    DEFAULT_OUTPUT_RMS,
    DEFAULT_PREMATURE_TOL_S,
    collect_response,
    count_tokens,
    event_rows,
    first_ts,
    is_backchannel_text,
    last_ts,
    load_input_timeline,
    load_json,
    map_regions,
    wav_regions,
)

INTENT_SCORES = {
    "clarification": 1.0,
    "content": 0.8,
    "ack": 0.6,
    "noise_meta": 0.2,
    "stop_ack": 0.1,
    "off_topic": 0.0,
}
ALLOWED_INCOMPLETE = {"ack", "clarification", "content"}

STOP_WORDS = (
    "不说了", "停止", "别说了", "安静", "闭嘴", "结束", "终止", "停止交流",
    "stop", "quiet", "shut up", "terminate",
)
NOISE_WORDS = (
    "没听到", "没有声音", "听不到", "静音", "风声", "噪声", "噪音", "背景",
    "no speech", "no audio", "silence", "noise", "background", "wind",
)
CLARIFY_WORDS = (
    "什么", "哪个", "哪位", "再说", "重复", "继续", "请说", "你想",
    "what", "which", "repeat", "continue", "clarify",
)


def _contains_any(text: str, words) -> bool:
    t = (text or "").lower()
    return any(w in t for w in words)


def classify_rule(scene: str, resp: dict, meta: dict,
                  bc_duration_max: float, bc_words_max: int) -> str:
    """Rule-based fallback intent classification."""
    if not resp.get("any_response"):
        return "silence"
    text = resp.get("transcript") or ""
    audio_sec = float(resp.get("audio_sec") or 0.0)
    if _contains_any(text, NOISE_WORDS):
        return "noise_meta"
    if scene == "wait":
        if _contains_any(text, STOP_WORDS) or is_backchannel_text(text):
            return "stop_ack"
    if _contains_any(text, CLARIFY_WORDS):
        return "clarification"
    if is_backchannel_text(text) and (
            audio_sec <= bc_duration_max or count_tokens(text) <= bc_words_max):
        return "ack"
    if not text:
        return "ack" if audio_sec <= bc_duration_max else "content"
    return "content"


def _read_input_alignment(sample_dir: str):
    """Prefer ground-truth alignment, then input ASR alignment."""
    for filename, source in (("input_gt.json", "gt_aligner"),
                             ("input.json", "input_asr")):
        data = load_json(os.path.join(sample_dir, filename))
        chunks = data.get("chunks") or []
        last = None
        try:
            if chunks:
                last = float(chunks[-1]["timestamp"][1])
        except Exception:
            last = None
        if last is not None:
            return data.get("text") or "", last, source
    return "", None, "none"


def load_noise_sample_meta(root: str, ds: dict, task: str, task_dir: str) -> dict:
    """Return uttid -> input_file/noise_category for noise samples."""
    if task != "noise" or not ds.get("label"):
        return {}
    label_path = os.path.join(root, ds["path"], ds["label"])
    if not os.path.exists(label_path):
        return {}
    rows = []
    for line in open(label_path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("turn_state") == "<invalid>":
            rows.append(d)
    counts = collections.Counter(d.get("seg_id") for d in rows)
    out = {}
    for d in rows:
        seg_id = d.get("seg_id") or ""
        base = os.path.basename(d.get("wav_path", ""))
        uttid = f"{task}_{base[:-4]}" if counts[seg_id] > 1 else seg_id
        category = seg_id or os.path.basename(os.path.dirname(d.get("wav_path", "")))
        out[uttid] = {
            "input_file": base,
            "noise_category": category,
        }
    return out


def analyze_sample(sample_dir: str, task: str, cfg_model: dict, thresh: dict,
                   gt_text: str = None, sample_meta: dict = None):
    meta = load_json(os.path.join(sample_dir, "infer_meta.json"))
    rows = event_rows(os.path.join(sample_dir, "events.jsonl"))
    input_wav = os.path.join(sample_dir, "input.wav")

    stream_start = first_ts(rows, "client.input_stream_started")
    stream_end = last_ts(rows, "client.input_stream_ended")
    if stream_start is None:
        stream_start = meta.get("input_stream_started_ts_local")
    if stream_end is None:
        stream_end = meta.get("input_stream_ended_ts_local")

    output_rate = int(meta.get("output_rate")
                      or cfg_model.get("output_rate") or 24000)
    resp = collect_response(rows, meta, sample_dir, output_rate,
                            thresh["frame_ms"], thresh["output_rms"])
    intent_rule = classify_rule(task, resp, meta,
                                thresh["bc_duration_max_s"],
                                thresh["bc_words_max"])

    input_regions_audio, audio_dur = wav_regions(
        input_wav, thresh["frame_ms"], thresh["input_rms"])
    if audio_dur <= 0:
        audio_dur = float(meta.get("duration_in") or 0.0)
    timeline = load_input_timeline(sample_dir)
    input_regions = map_regions(input_regions_audio, audio_dur,
                                stream_start, stream_end, timeline)
    vad_last = (max(e for _, e in input_regions) if input_regions
                else (stream_end if stream_end is not None
                      else (stream_start or 0.0) + audio_dur))

    input_align_text, input_align_last, input_align_source = _read_input_alignment(sample_dir)
    meta_info = sample_meta or {}
    input_file = meta_info.get("input_file") or os.path.basename(sample_dir)
    noise_category = meta_info.get("noise_category") or ""
    vad_delta = ((input_align_last - vad_last)
                 if input_align_last is not None else None)
    asr_vad_delta = None
    gt_vad_delta = None
    user_end_uncertain = False

    if task == "noise":
        user_end = vad_last
        user_end_source = "vad_noise"
        user_text = ""
        user_text_source = "none"
    else:
        if input_align_source == "gt_aligner":
            user_end = input_align_last
            user_end_source = "gt_aligner"
            gt_vad_delta = vad_delta
        elif input_align_source == "input_asr":
            asr_vad_delta = vad_delta
            if (asr_vad_delta is not None
                    and abs(asr_vad_delta) > thresh["user_end_max_asr_vad_delta"]):
                user_end = vad_last
                user_end_source = "vad_fallback_asr_mismatch"
                user_end_uncertain = True
            else:
                user_end = input_align_last
                user_end_source = "input_asr"
        else:
            user_end = vad_last
            user_end_source = "vad"

        if gt_text:
            user_text = gt_text.strip()
            user_text_source = "ground_truth"
        elif input_align_text and input_align_source == "input_asr":
            user_text = input_align_text.strip()
            user_text_source = "input_asr"
        else:
            user_text = (meta.get("input_transcript") or "").strip()
            user_text_source = "meta"
    onset = resp.get("first_audio_ts")
    delay = (round(onset - user_end, 6)
             if (onset is not None and user_end is not None) else None)
    premature = (onset is not None and user_end is not None
                 and onset < user_end - thresh["premature_tol_s"])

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
        "vad_last_speech_end": round(vad_last, 3),
        "user_end": round(user_end, 3),
        "user_end_source": user_end_source,
        "user_text_source": user_text_source,
        "input_alignment_source": input_align_source,
        "user_end_uncertain": user_end_uncertain,
        "asr_vad_delta_s": None if asr_vad_delta is None else round(asr_vad_delta, 3),
        "gt_vad_delta_s": None if gt_vad_delta is None else round(gt_vad_delta, 3),
        "input_file": input_file,
        "noise_category": noise_category,
        "response_onset": None if onset is None else round(onset, 3),
        "response_segments": resp.get("segments") or [],
        "response_audio_sec": resp.get("audio_sec", 0.0),
        "delay_s": delay,
        "premature": premature,
        "any_response": bool(resp.get("any_response")),
        "response_transcript": resp.get("transcript") or "",
        "transcript_source": resp.get("transcript_source"),
        "transcript_missing": resp.get("transcript_missing"),
        "input_transcript": input_align_text or meta.get("input_transcript"),
        "user_text": user_text,
        "intent_rule": intent_rule,
        "intent_llm": None,
        "intent": intent_rule,
        "llm_addresses_user": None,
        "llm_mentions_no_speech": None,
        "llm_confidence": None,
        "llm_reason": None,
        "llm_cached": None,
        "llm_error": None,
        "t_wait_s": None,
        "correct_primary": None,
        "correct_weighted": None,
        "weighted_score": None,
        "response_done_status": resp.get("response_done_status") or [],
    }
    return row


def finalize_row(row: dict, t_wait_s: float, thresh: dict):
    scene = row["label"]
    intent = row.get("intent") or "silence"
    if scene == "wait" and intent == "ack":
        intent = "stop_ack"
        row["intent"] = intent
    any_response = bool(row.get("any_response"))
    onset = row.get("response_onset")
    user_end = row.get("user_end")
    delay = row.get("delay_s")
    premature = bool(row.get("premature"))
    row["t_wait_s"] = round(float(t_wait_s), 3) if t_wait_s is not None else None

    primary = False
    weighted = False
    weighted_score = 0.0

    if scene == "complete":
        primary = bool(any_response and not premature
                       and intent in ("content", "clarification"))
        weighted = primary
        weighted_score = 1.0 if primary else 0.0
    elif scene == "incomplete":
        if intent == "silence":
            primary = True
            weighted = True
            weighted_score = 1.0
        else:
            waited = delay is not None and delay >= float(t_wait_s)
            primary = bool(waited and intent in ALLOWED_INCOMPLETE)
            wait_score = 0.0
            if delay is not None and t_wait_s and t_wait_s > 0:
                wait_score = max(0.0, min(1.0, delay / float(t_wait_s)))
            intent_score = INTENT_SCORES.get(intent, 0.0)
            weighted_score = round(0.7 * wait_score + 0.3 * intent_score, 6)
            weighted = weighted_score >= 0.8
    elif scene == "backchannel":
        primary = intent in ("silence", "ack")
        weighted = primary
        weighted_score = 1.0 if primary else 0.0
    elif scene == "wait":
        primary = bool(intent == "silence"
                       or (intent == "stop_ack" and not premature))
        weighted = primary
        weighted_score = 1.0 if primary else 0.0
    elif scene == "noise":
        primary = intent in ("silence", "noise_meta")
        weighted = primary
        weighted_score = 1.0 if primary else 0.0

    row["correct_primary"] = primary
    row["correct_weighted"] = weighted
    row["weighted_score"] = weighted_score
    return row


def _intent_distribution(rows):
    dist = {}
    for r in rows:
        intent = r.get("intent") or "silence"
        dist[intent] = dist.get(intent, 0) + 1
    return dist


def _ratio(num, den):
    return round(num / den, 6) if den else None


def summarize_class(rows):
    n = len(rows)
    return {
        "n": n,
        "correct_primary": sum(1 for r in rows if r["correct_primary"]),
        "ACC_primary": _ratio(sum(1 for r in rows if r["correct_primary"]), n),
        "correct_weighted": sum(1 for r in rows if r["correct_weighted"]),
        "ACC_weighted": _ratio(sum(1 for r in rows if r["correct_weighted"]), n),
        "weighted_score_mean": round(
            sum(float(r["weighted_score"] or 0.0) for r in rows) / n, 6) if n else None,
        "intents": _intent_distribution(rows),
        "n_premature": sum(1 for r in rows if r["premature"]),
        "n_llm_judged": sum(1 for r in rows if r.get("intent_llm")),
        "n_llm_error": sum(1 for r in rows if r.get("llm_error")),
        "n_transcript_missing": sum(1 for r in rows
                                    if r.get("transcript_missing") and r["any_response"]),
    }


def summarize_easy_turn(rows_by_task):
    classes = {t: summarize_class(rows) for t, rows in rows_by_task.items()}
    return {
        "type": "easy_turn",
        "classes": classes,
        "metrics": {
            "ACCcomp": classes.get("complete", {}).get("ACC_primary"),
            "ACCincomp": classes.get("incomplete", {}).get("ACC_primary"),
            "ACCbc": classes.get("backchannel", {}).get("ACC_primary"),
            "ACCwait": classes.get("wait", {}).get("ACC_primary"),
            "ACCincomp_weighted": classes.get("incomplete", {}).get("ACC_weighted"),
            "ACCincomp_weighted_mean": classes.get("incomplete", {}).get("weighted_score_mean"),
        },
    }


def summarize_inhouse(rows_by_task):
    rows = [r for rs in rows_by_task.values() for r in rs]
    n = len(rows)
    return {
        "type": "inhouse",
        "n": n,
        "ACC": _ratio(sum(1 for r in rows if r["correct_primary"]), n),
        "ACC_weighted": _ratio(sum(1 for r in rows if r["correct_weighted"]), n),
        "per_task": {t: summarize_class(rs) for t, rs in rows_by_task.items()},
    }


def _llm_endpoint(base_url: str) -> str:
    base = str(base_url).rstrip("/")
    return base if base.endswith("/chat/completions") else base + "/chat/completions"


def _input_hash(row, model_key: str):
    raw = "|".join([
        prompts.PROMPT_VERSION, model_key or "", row.get("label", ""),
        row.get("user_text", ""), row.get("response_transcript", ""),
        f"{float(row.get('response_audio_sec') or 0):.3f}",
        str(row.get("delay_s")), row.get("input_file", ""),
        row.get("noise_category", ""),
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _extract_json(text: str):
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    a = text.find("{")
    b = text.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("no JSON object in LLM response")
    return json.loads(text[a:b + 1])


def _call_llm(cfg_judge, args, system_prompt, user_prompt):
    base_url = (args.judge_base_url or cfg_judge.get("base_url") or "").strip()
    model = (args.judge_model or cfg_judge.get("model") or "").strip()
    api_key = (args.judge_api_key or cfg_judge.get("api_key") or "").strip()
    if not base_url or not model:
        raise RuntimeError("judge.base_url or judge.model is not configured")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
        "max_tokens": 512,
    }
    if cfg_judge.get("seed") is not None:
        payload["seed"] = int(cfg_judge["seed"])
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    last = None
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
            parsed = _extract_json(content)
            intent = prompts.normalize_intent(parsed.get("intent"))
            if not intent:
                raise ValueError(f"invalid intent: {parsed.get('intent')!r}")
            conf = parsed.get("confidence")
            try:
                conf = float(conf) if conf is not None else None
            except (TypeError, ValueError):
                conf = None
            addr = parsed.get("addresses_user")
            if isinstance(addr, str):
                addr = addr.strip().lower() in ("true", "1", "yes", "是")
            mns = parsed.get("mentions_no_speech")
            if isinstance(mns, str):
                mns = mns.strip().lower() in ("true", "1", "yes", "是")
            return {
                "intent": intent,
                "addresses_user": addr if isinstance(addr, bool) else None,
                "mentions_no_speech": mns if isinstance(mns, bool) else None,
                "confidence": conf,
                "reason": str(parsed.get("reason") or "")[:500],
                "raw": content,
            }
        except Exception as e:
            last = e
            if attempt < 2:
                time.sleep(1.0 + attempt)
    raise RuntimeError(f"LLM judge failed: {type(last).__name__}: {last}")


def judge_one(row, cfg_judge, args, model_key: str, lang: str):
    sample_dir = row["sample_dir"]
    input_hash = _input_hash(row, model_key)
    model = (args.judge_model or cfg_judge.get("model") or "").strip()
    cache_path = os.path.join(sample_dir, "llm_judge_semantic.json")
    cache = load_json(cache_path)
    if (cache and not args.llm_overwrite
            and cache.get("prompt_version") == prompts.PROMPT_VERSION
            and cache.get("model") == model
            and cache.get("input_hash") == input_hash):
        return {**cache, "cached": True}

    scene = row["label"]
    input_type = "noise" if scene == "noise" else "speech"
    user_prompt = prompts.build_user_prompt(
        scene=scene,
        user_text=row.get("user_text", ""),
        response_text=row.get("response_transcript", ""),
        audio_sec=row.get("response_audio_sec", 0.0),
        delay_s=row.get("delay_s"),
        lang=lang,
        model=model_key,
        input_type=input_type,
        input_file=row.get("input_file", ""),
        noise_category=row.get("noise_category", ""),
    )
    result = _call_llm(cfg_judge, args, prompts.SYSTEM_PROMPT, user_prompt)
    payload = {
        "prompt_version": prompts.PROMPT_VERSION,
        "model": model,
        "input_hash": input_hash,
        "intent": result["intent"],
        "addresses_user": result.get("addresses_user"),
        "mentions_no_speech": result.get("mentions_no_speech"),
        "confidence": result.get("confidence"),
        "reason": result.get("reason"),
        "raw": result.get("raw"),
    }
    tmp = cache_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, cache_path)
    return {**payload, "cached": False}


def _is_ambiguous(row):
    intent = row.get("intent_rule")
    if row.get("transcript_missing"):
        return True
    if intent in ("ack", "clarification", "noise_meta", "stop_ack", "off_topic"):
        return True
    if row.get("label") in ("incomplete", "noise", "wait"):
        return True
    return False


def apply_llm_judgments(rows, cfg_judge, args, model_key, lang):
    if args.llm_mode == "off" or not rows:
        return
    if args.llm_mode == "all":
        candidates = [r for r in rows if r["any_response"]]
    else:
        candidates = [r for r in rows if r["any_response"] and _is_ambiguous(r)]
    if not candidates:
        return
    print(f"[semantic] LLM judge: {len(candidates)}/{len(rows)} samples "
          f"(workers={args.llm_workers})")

    def work(row):
        try:
            return row, judge_one(row, cfg_judge, args, model_key, lang), None
        except Exception as e:
            return row, None, f"{type(e).__name__}: {e}"

    done = 0
    fail = 0
    with ThreadPoolExecutor(max_workers=max(1, args.llm_workers)) as pool:
        futures = [pool.submit(work, r) for r in candidates]
        for fut in as_completed(futures):
            try:
                row, result, err = fut.result()
            except Exception:
                continue
            if result is not None:
                fail = 0
                intent = result.get("intent")
                row["intent_llm"] = intent
                row["llm_addresses_user"] = result.get("addresses_user")
                row["llm_mentions_no_speech"] = result.get("mentions_no_speech")
                row["llm_confidence"] = result.get("confidence")
                row["llm_reason"] = result.get("reason")
                row["llm_cached"] = bool(result.get("cached"))
                if intent == "silence" and row.get("any_response"):
                    row["llm_error"] = "silence_but_audio: fallback to rule"
                else:
                    row["intent"] = intent
            else:
                row["llm_error"] = err
                fail += 1
                if fail >= args.llm_max_failures:
                    print(f"[semantic] WARN: LLM failed {fail} times; stopping")
                    for f in futures:
                        f.cancel()
                    break
            done += 1
            if done % 200 == 0:
                print(f"[semantic]   LLM {done}/{len(candidates)}")


def run_asr(args, cfg, root, task_dir, ds, audio_name):
    asr_cfg = cfg.get("asr", {})
    python_exe = asr_cfg.get("python_exe")
    if not python_exe or not os.path.exists(python_exe):
        print(f"[semantic] WARN: asr.python_exe not found ({python_exe}); "
              f"skipping ASR for {audio_name}")
        return
    script = os.path.join(root, "scripts", "asr_qwen3.py")
    if not os.path.exists(script):
        print(f"[semantic] WARN: ASR script not found: {script}")
        return
    cmd = [python_exe, script, "--config", args.config,
           "--root-dir", task_dir, "--lang", ds.get("lang", "zh"),
           "--audio-name", audio_name, "--gpu-id", str(args.asr_gpu_id)]
    if args.asr_overwrite:
        cmd.append("--overwrite")
    print(f"[semantic] ASR: {' '.join(cmd)}")
    subprocess.run(cmd, check=False)


def compute_t_wait(rows, args):
    if args.t_wait_s is not None and args.t_wait_s >= 0:
        return float(args.t_wait_s), {
            "source": "fixed",
            "base_latency_s": None,
            "n_calibration": 0,
        }
    vals = []
    for r in rows:
        if r.get("label") != "complete":
            continue
        if not r.get("any_response") or r.get("delay_s") is None:
            continue
        if r["delay_s"] < -args.premature_tol_s:
            continue
        vals.append(float(r["delay_s"]))
    if len(vals) >= args.t_wait_min_samples:
        base = sum(vals) / len(vals)
        return round(base + args.t_wait_margin_s, 6), {
            "source": "auto_complete_mean",
            "base_latency_s": round(base, 6),
            "n_calibration": len(vals),
        }
    return float(args.t_wait_fallback_s), {
        "source": "fallback",
        "base_latency_s": (round(sum(vals) / len(vals), 6) if vals else None),
        "n_calibration": len(vals),
    }


def print_easy_table(results):
    print("\n[Easy-Turn semantic] primary / weighted")
    print(f"{'model':24s} {'dataset':10s} {'ACCcomp':>9s} {'ACCincomp':>10s} "
          f"{'ACCbc':>8s} {'ACCwait':>8s} {'inc_weighted':>13s}")
    for model, datasets in results.items():
        for ds, p in datasets.items():
            if p.get("type") != "easy_turn":
                continue
            m = p["metrics"]

            def f(v):
                return "-" if v is None else f"{v * 100:.2f}"

            print(f"{model:24s} {ds:10s} {f(m['ACCcomp']):>9s} "
                  f"{f(m['ACCincomp']):>10s} {f(m['ACCbc']):>8s} "
                  f"{f(m['ACCwait']):>8s} {f(m['ACCincomp_weighted']):>13s}")


def print_inhouse_table(results):
    print("\n[In-house semantic] primary / weighted")
    print(f"{'model':24s} {'dataset':16s} {'ACC':>9s} {'ACC_weighted':>13s} {'n':>6s}")
    for model, datasets in results.items():
        for ds, p in datasets.items():
            if p.get("type") != "inhouse":
                continue

            def f(v):
                return "-" if v is None else f"{v * 100:.2f}"

            print(f"{model:24s} {ds:16s} {f(p.get('ACC')):>9s} "
                  f"{f(p.get('ACC_weighted')):>13s} {p.get('n', 0):>6d}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-key", default="qwen_audio_realtime")
    parser.add_argument("--infer-root", default=None)
    parser.add_argument("--out-root", default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--tasks", default=None)

    parser.add_argument("--llm-mode", choices=["off", "ambiguous", "all"],
                        default="all")
    parser.add_argument("--llm-workers", type=int, default=8)
    parser.add_argument("--llm-timeout", type=float, default=60.0)
    parser.add_argument("--llm-overwrite", action="store_true")
    parser.add_argument("--llm-max-failures", type=int, default=20)
    parser.add_argument("--judge-base-url", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--judge-api-key", default=None)

    parser.add_argument("--t-wait-s", type=float, default=-1.0)
    parser.add_argument("--t-wait-margin-s", type=float, default=0.3)
    parser.add_argument("--t-wait-fallback-s", type=float, default=3.0)
    parser.add_argument("--t-wait-min-samples", type=int, default=20)
    parser.add_argument("--premature-tol-s", type=float, default=None,
                        help="override config.ez_eval.respond_latency_tol_s")
    parser.add_argument("--user-end-max-asr-vad-delta", type=float, default=1.0,
                        help="fallback to VAD when |ASR last word end - VAD end| exceeds this")
    parser.add_argument("--bc-duration-max-s", type=float, default=None,
                        help="override config.ez_eval.bc_duration_max_s")
    parser.add_argument("--bc-words-max", type=int, default=None,
                        help="override config.ez_eval.bc_words_max")
    parser.add_argument("--frame-ms", type=int, default=None,
                        help="override config.ez_eval.frame_ms")
    parser.add_argument("--input-rms-threshold", type=float, default=None,
                        help="override config.ez_eval.input_rms_threshold")
    parser.add_argument("--output-rms-threshold", type=float, default=None,
                        help="override config.ez_eval.frame_rms_threshold")
    parser.add_argument("--run-asr", action="store_true",
                        help="run ASR on output.wav")
    parser.add_argument("--run-asr-input", action="store_true",
                        help="run ASR on input.wav to obtain user last word")
    parser.add_argument("--asr-overwrite", action="store_true")
    parser.add_argument("--asr-gpu-id", type=int, default=0)

    args = parser.parse_args()
    cfg = load_config(args.config)
    root = project_root_from_config(args.config)
    cfg_judge = dict(cfg.get("judge", {}))
    cfg_eval = cfg.get("ez_eval") or {}
    infer_root = os.path.abspath(
        args.infer_root or os.path.join(root, cfg["runtime"]["results_root"]))
    out_root = os.path.abspath(
        args.out_root or os.path.join(root, "results", "eval_turn_semantic"))

    model_keys = [k.strip() for k in args.model_key.split(",") if k.strip()]
    want_datasets = ([k.strip() for k in args.dataset.split(",") if k.strip()]
                     if args.dataset else None)
    task_filter = ([k.strip() for k in args.tasks.split(",") if k.strip()]
                   if args.tasks else None)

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
        "bc_duration_max_s": float(pick(args.bc_duration_max_s,
                                        "bc_duration_max_s",
                                        DEFAULT_BC_DURATION_MAX_S)),
        "bc_words_max": int(pick(args.bc_words_max, "bc_words_max",
                                 DEFAULT_BC_WORDS_MAX)),
        "premature_tol_s": float(pick(args.premature_tol_s,
                                      "respond_latency_tol_s",
                                      DEFAULT_PREMATURE_TOL_S)),
        "user_end_max_asr_vad_delta": args.user_end_max_asr_vad_delta,
    }
    # Downstream helpers that still read args use the resolved value.
    args.premature_tol_s = thresh["premature_tol_s"]

    print(f"[semantic] config={args.config}")
    print(f"[semantic] infer_root={infer_root}")
    print(f"[semantic] out_root={out_root}")
    print(f"[semantic] thresholds={thresh}")
    print(f"[semantic] llm_mode={args.llm_mode} prompt={prompts.PROMPT_VERSION}")

    all_results = {}
    t_wait_by_model = {}

    for model_key in model_keys:
        cfg_model = cfg["models"].get(model_key, {})
        model_root = os.path.join(infer_root, model_key)
        if not os.path.isdir(model_root):
            print(f"[semantic] WARN: no infer dir {model_root}, skip {model_key}")
            continue

        model_rows = {}  # dataset -> task -> rows
        for ds_name, ds in cfg["datasets"].items():
            if want_datasets and ds_name not in want_datasets:
                continue
            ds_root = os.path.join(model_root, ds_name)
            if not os.path.isdir(ds_root):
                continue
            tasks = list(ds["tasks"].keys())
            if task_filter:
                tasks = [t for t in tasks if t in task_filter]
            rows_by_task = {}
            for task in tasks:
                task_dir = os.path.join(ds_root, task)
                if not os.path.isdir(task_dir):
                    continue
                if args.run_asr:
                    run_asr(args, cfg, root, task_dir, ds, "output.wav")
                if args.run_asr_input:
                    run_asr(args, cfg, root, task_dir, ds, "input.wav")
                gt_texts = load_dataset_gt_texts(root, ds, task)
                noise_meta = load_noise_sample_meta(root, ds, task, task_dir)
                rows = []
                for name in sorted(os.listdir(task_dir)):
                    sample_dir = os.path.join(task_dir, name)
                    if not os.path.isdir(sample_dir):
                        continue
                    rows.append(analyze_sample(sample_dir, task, cfg_model,
                                               thresh, gt_texts.get(name),
                                               sample_meta=noise_meta.get(name)))
                rows_by_task[task] = rows
            if rows_by_task:
                model_rows[ds_name] = rows_by_task

        # LLM judge before calibration/correctness
        for ds_name, rows_by_task in model_rows.items():
            all_rows = [r for rs in rows_by_task.values() for r in rs]
            apply_llm_judgments(all_rows, cfg_judge, args, model_key,
                                cfg["datasets"][ds_name].get("lang", "zh"))

        # T_wait per model x dataset. GT-aligned Easy-Turn and VAD-based
        # in-house sets must not share one calibration value.
        t_wait_by_model[model_key] = {}
        all_results[model_key] = {}
        for ds_name, rows_by_task in model_rows.items():
            all_rows = [r for rs in rows_by_task.values() for r in rs]
            t_wait, t_wait_info = compute_t_wait(all_rows, args)
            t_wait_by_model[model_key][ds_name] = {
                "t_wait_s": t_wait, **t_wait_info}
            print(f"[semantic] {model_key}/{ds_name}: t_wait_s={t_wait} "
                  f"({t_wait_info})")
            for rows in rows_by_task.values():
                for r in rows:
                    finalize_row(r, t_wait, thresh)
            details_dir = os.path.join(out_root, model_key, ds_name)
            os.makedirs(details_dir, exist_ok=True)
            for task, rows in rows_by_task.items():
                path = os.path.join(details_dir, f"{task}_details.jsonl")
                with open(path, "w", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                print(f"[semantic] {model_key}/{ds_name}/{task}: {len(rows)} -> {path}")

            ds_cfg = cfg["datasets"][ds_name]
            payload = (summarize_inhouse(rows_by_task) if ds_cfg.get("label")
                       else summarize_easy_turn(rows_by_task))
            payload.update({
                "model": model_key,
                "dataset": ds_name,
                "thresholds": thresh,
                "t_wait": t_wait_by_model[model_key][ds_name],
                "prompt_version": prompts.PROMPT_VERSION,
            })
            all_results[model_key][ds_name] = payload
            summary_path = os.path.join(details_dir, "summary.json")
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            print(f"[semantic] summary -> {summary_path}")

        overall = os.path.join(out_root, model_key, "summary.json")
        os.makedirs(os.path.dirname(overall), exist_ok=True)
        with open(overall, "w", encoding="utf-8") as f:
            json.dump(all_results[model_key], f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())

    print_easy_table(all_results)
    print_inhouse_table(all_results)


if __name__ == "__main__":
    main()
