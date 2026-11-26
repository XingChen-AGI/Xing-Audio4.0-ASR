#!/usr/bin/env python3
"""Shared turn-taking inference utilities.

- load_config(): read a YAML config file
- load_input_pcm(): resample any WAV to mono PCM16 at the target rate
- SynchronizedRecorder: wall-clock aligned recorder
- write_pcm16_wav() / build_input_timeline_wav() / write_input_timeline():
  write input audio and align it to the output timeline
- iter_ez_samples() / iter_label_samples(): dataset enumeration
- append_log() / write_result_json(): append-only logging

Conventions:
- standard library first; no heavy audio dependencies
- resume by skipping samples with infer_meta.json
- append per-sample failures to errors.log and continue
- pass config values through without hidden defaults
"""

import array
import asyncio
import collections
import json
import os
import struct
import time
import wave


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    """Load a YAML config file."""
    import yaml
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_root_from_config(config_path: str) -> str:
    """Return the project root inferred from the config path.

    Relative paths in the config are resolved from this root.
    """
    d = os.path.dirname(os.path.abspath(config_path))
    if os.path.basename(d) == "config":
        return os.path.dirname(d)
    return d


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def _read_wav(path: str):
    """Read a WAV file into (samples: list[float], sample_rate: int).

    RIFF is parsed manually to support float WAV files (format tag 3).
    Multi-channel audio is mixed down to mono.
    """
    with open(path, "rb") as f:
        riff = f.read(12)
        if riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise ValueError(f"not a RIFF/WAVE file: {path}")

        fmt = None
        data = None
        pos = 12
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            cid = hdr[:4]
            size = struct.unpack("<I", hdr[4:8])[0]
            body = f.read(size)
            if size % 2 == 1:
                f.read(1)  # pad byte
            if cid == b"fmt ":
                fmt = struct.unpack("<HHIIHH", body[:16])
            elif cid == b"data":
                data = body
            pos += 8 + size + (size % 2)
            if data is not None and fmt is not None:
                break

    if fmt is None or data is None:
        raise ValueError(f"missing fmt/data chunk: {path}")

    (w_format, n_channels, sample_rate, _byte_rate, _align, bits) = fmt

    if w_format == 1:  # PCM int
        if bits == 16:
            n = len(data) // 2
            ints = struct.unpack("<%dh" % n, data[: n * 2])
            raw = [ints[i * n_channels + c] / 32768.0
                   for i in range(n // n_channels) for c in range(n_channels)]
            if n_channels > 1:
                frames = n // n_channels
                raw = [sum(ints[i * n_channels + c] for c in range(n_channels)) / n_channels / 32768.0
                       for i in range(frames)]
            else:
                raw = [v / 32768.0 for v in ints]
        elif bits == 32:
            n = len(data) // 4
            ints = struct.unpack("<%di" % n, data[: n * 4])
            if n_channels > 1:
                frames = n // n_channels
                raw = [sum(ints[i * n_channels + c] for c in range(n_channels)) / n_channels / 2147483648.0
                       for i in range(frames)]
            else:
                raw = [v / 2147483648.0 for v in ints]
        else:
            raise ValueError(f"unsupported PCM bits={bits}: {path}")
    elif w_format == 3:  # IEEE float
        if bits == 32:
            n = len(data) // 4
            vals = struct.unpack("<%df" % n, data[: n * 4])
            if n_channels > 1:
                frames = n // n_channels
                raw = [sum(vals[i * n_channels + c] for c in range(n_channels)) / n_channels
                       for i in range(frames)]
            else:
                raw = list(vals)
        elif bits == 64:
            n = len(data) // 8
            vals = struct.unpack("<%dd" % n, data[: n * 8])
            if n_channels > 1:
                frames = n // n_channels
                raw = [sum(vals[i * n_channels + c] for c in range(n_channels)) / n_channels
                       for i in range(frames)]
            else:
                raw = list(vals)
        else:
            raise ValueError(f"unsupported float bits={bits}: {path}")
    else:
        raise ValueError(f"unsupported wav format tag={w_format}: {path}")

    return raw, sample_rate


def _resample_linear(samples, sr_from: int, sr_to: int):
    """Linear-interpolation resampling."""
    if sr_from == sr_to:
        return samples
    n_from = len(samples)
    if n_from == 0:
        return []
    n_to = int(round(n_from * sr_to / sr_from))
    out = []
    step = (n_from - 1) / max(n_to - 1, 1)
    for i in range(n_to):
        x = i * step
        i0 = int(x)
        i1 = min(i0 + 1, n_from - 1)
        frac = x - i0
        out.append(samples[i0] * (1.0 - frac) + samples[i1] * frac)
    return out


def load_input_pcm(wav_path: str, target_sr: int):
    """Return (pcm16 bytes, duration_sec), resampled to target_sr."""
    raw, sr = _read_wav(wav_path)
    if sr != target_sr:
        raw = _resample_linear(raw, sr, target_sr)
    duration = len(raw) / target_sr
    ints = array.array("h", [max(-32768, min(32767, int(v * 32767.0))) for v in raw])
    return ints.tobytes(), duration


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

REC_TICK_MS = 10


class SynchronizedRecorder:
    """Wall-clock aligned recorder.

    Sample position 0 corresponds to the moment the recorder actually starts.
    Silence is filled up to the current wall-clock position; received model
    audio is placed at its arrival position. Recording stops after target_sec.
    """

    def __init__(self, out_sr: int, target_sec: float, outfile: str):
        self.out_sr = out_sr
        self.target_samples = int(round(target_sec * out_sr))
        self.queue: asyncio.Queue[tuple] = asyncio.Queue()
        self.outfile = outfile

        self.tick_samples = out_sr * REC_TICK_MS // 1000
        self._silence = array.array("h", [0] * self.tick_samples)

        self.count = 0
        self.muted = False
        self.running = True
        self.audio_samples_written = 0
        self.silence_samples_written = 0
        self.started_wall_ts = None
        self._started_event = asyncio.Event()

    async def wait_started(self, timeout: float = None):
        """Wait until the recorder has opened the WAV file and set its start time."""
        if timeout is None:
            await self._started_event.wait()
        else:
            await asyncio.wait_for(self._started_event.wait(), timeout=timeout)

    async def add(self, pcm: bytes):
        """Enqueue a model audio chunk with its arrival timestamp."""
        if self.muted:
            self.muted = False
        await self.queue.put((time.time(), pcm))

    def interrupt(self):
        """Handle an interruption: clear queued audio and write silence."""
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self.muted = True

    def stop(self):
        self.running = False

    def _write_silence(self, wf, n: int):
        """Write n silence samples."""
        while n > 0:
            k = min(n, self.tick_samples)
            wf.writeframes(self._silence[:k].tobytes())
            self.count += k
            self.silence_samples_written += k
            n -= k

    async def run(self):
        os.makedirs(os.path.dirname(self.outfile), exist_ok=True)
        wf = wave.open(self.outfile, "wb")
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(self.out_sr)
        started = time.time()
        self.started_wall_ts = started
        self._started_event.set()

        try:
            while True:
                if self.count >= self.target_samples:
                    if not self.running:
                        break
                    await asyncio.sleep(0.01)
                    continue

                if not self.muted and not self.queue.empty():
                    arrival_ts, pcm = self.queue.get_nowait()
                    smp = array.array("h")
                    smp.frombytes(pcm)
                    if not smp:
                        continue
                    desired = int(round((arrival_ts - started) * self.out_sr))
                    if desired < self.count:
                        desired = self.count
                    if desired > self.target_samples:
                        desired = self.target_samples
                    if desired > self.count:
                        self._write_silence(wf, desired - self.count)
                    n = min(len(smp), self.target_samples - self.count)
                    if n > 0:
                        wf.writeframes(smp[:n].tobytes())
                        self.count += n
                        self.audio_samples_written += n
                    await asyncio.sleep(0)
                    continue

                now_pos = int(round((time.time() - started) * self.out_sr))
                if now_pos > self.count:
                    self._write_silence(
                        wf, min(now_pos, self.target_samples) - self.count)
                    continue
                await asyncio.sleep(self.tick_samples / self.out_sr)

            if self.count < self.target_samples:
                self._write_silence(wf, self.target_samples - self.count)
        finally:
            wf.close()

    @property
    def stats(self) -> dict:
        return {
            "audio_sec": round(self.audio_samples_written / self.out_sr, 3),
            "silence_sec": round(self.silence_samples_written / self.out_sr, 3),
        }


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def write_pcm16_wav(path: str, pcm: bytes, sample_rate: int):
    """Write mono PCM16 bytes to a WAV file atomically.

    The sample rate must be the model input rate (16 kHz for Qwen, 24 kHz for
    StepAudio), not the source WAV rate or the output rate.
    """
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    try:
        with open(tmp, "wb") as f:
            wf = wave.open(f, "wb")
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm)
            wf.close()
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def build_input_timeline_wav(pcm: bytes, input_rate: int, chunks,
                             recorder_started_ts: float, duration_sec: float,
                             out_path: str):
    """Place sent chunks on the output.wav timeline.

    chunks: [[audio_pos_sec, send_ts_local], ...] on the same time base as
    recorder_started_ts. Output rate is input_rate; duration is duration_sec;
    time 0 is the recorder start. Gaps caused by real-time sending are filled
    with silence.
    """
    total = int(round(duration_sec * input_rate))
    if total <= 0 or not chunks:
        return None
    buf = bytearray(total * 2)
    prev_end = 0
    for i, (pos_s, send_ts) in enumerate(chunks):
        start = int(round((send_ts - recorder_started_ts) * input_rate))
        if start < 0:
            start = 0
        if start < prev_end:
            start = prev_end
        src_start = int(round(pos_s * input_rate))
        if i + 1 < len(chunks):
            src_end = int(round(chunks[i + 1][0] * input_rate))
        else:
            src_end = len(pcm) // 2
        n = max(0, src_end - src_start)
        end = min(start + n, total)
        if end > start:
            buf[start * 2:end * 2] = pcm[src_start * 2:src_start * 2 + (end - start) * 2]
        prev_end = end
    write_pcm16_wav(out_path, bytes(buf), input_rate)
    return out_path


def write_input_timeline(out_dir: str, pcm: bytes, input_rate: int, chunks,
                         recorder_started_ts: float, duration_sec: float):
    """Write input_timeline.json and input_timeline.wav.

    Returns (json_path, wav_path), or (None, None) when chunks is empty.
    """
    if not chunks or recorder_started_ts is None:
        return None, None
    json_path = os.path.join(out_dir, "input_timeline.json")
    wav_path = os.path.join(out_dir, "input_timeline.wav")
    payload = {
        "input_rate": input_rate,
        "recorder_started_ts_local": round(recorder_started_ts, 6),
        "record_sec": round(duration_sec, 6),
        "chunks": chunks,  # [[audio_pos_sec, send_ts_local], ...]
    }
    tmp = json_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, json_path)
    build_input_timeline_wav(pcm, input_rate, chunks, recorder_started_ts,
                             duration_sec, wav_path)
    return json_path, wav_path


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def iter_ez_samples(task_dir: str, category: str):
    """Enumerate Easy-Turn samples.

    Supports both layouts:
    - Chinese: {task_dir}/{real,synthetic}/*.wav
    - English: {task_dir}/*.wav with numeric stems

    Non-WAV index files are skipped.
    """
    samples = []
    subset_dirs = [s for s in ("real", "synthetic")
                   if os.path.isdir(os.path.join(task_dir, s))]
    if subset_dirs:
        for subset in subset_dirs:
            sub_dir = os.path.join(task_dir, subset)
            for name in sorted(os.listdir(sub_dir)):
                if not name.endswith(".wav"):
                    continue
                stem = name[:-4]
                uttid = stem if stem.startswith(f"{category}_") else f"{category}_{stem}"
                samples.append((uttid, os.path.join(sub_dir, name)))
        samples.sort(key=lambda x: (x[0].split("_")[1] != "real", x[0]))
    else:
        for name in sorted(os.listdir(task_dir)):
            if not name.endswith(".wav"):
                continue
            stem = name[:-4]
            uttid = stem if stem.startswith(f"{category}_") else f"{category}_{stem}"
            samples.append((uttid, os.path.join(task_dir, name)))
        samples.sort()
    return samples


def iter_label_samples(ds_root: str, label_file: str, task: str):
    """Enumerate label-driven in-house samples.

    Each label line contains {seg_id, text, turn_state, wav_path}.
    WAV files are matched by basename under ds_root. When seg_id is not unique,
    the uttid becomes {task}_{wav_stem} to keep output directories unique.
    """
    state_map = {"complete": "<complete>", "incomplete": "<incomplete>",
                 "noise": "<invalid>"}
    want_state = state_map[task]
    label_path = os.path.join(ds_root, label_file)
    if not os.path.exists(label_path):
        raise SystemExit(f"label file not found: {label_path}")

    wav_index = {}
    for dirpath, _, files in os.walk(ds_root):
        for fn in files:
            if fn.endswith(".wav"):
                wav_index.setdefault(fn, os.path.join(dirpath, fn))

    seg_counts = collections.Counter()
    label_rows = []
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if d.get("turn_state") != want_state:
                continue
            seg_counts[d["seg_id"]] += 1
            label_rows.append(d)

    samples = []
    for d in label_rows:
        base = d["wav_path"].split("/")[-1]
        wav = wav_index.get(base)
        if wav is None:
            print(f"[iter_label_samples] WARN: label wav not found: {d['seg_id']} -> {base}")
            continue
        if seg_counts[d["seg_id"]] > 1:
            uttid = f"{task}_{base[:-4]}"
        else:
            uttid = d["seg_id"]
        samples.append((uttid, wav))
    return samples



# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------

def append_log(log_path: str, message: str):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(message + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_result_json(path: str, payload: dict):
    """Append one inference metadata record to a JSONL file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
