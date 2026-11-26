# Qwen-Audio-3.1-ASR-Flash — ContextASR-Speech_Mandarin evaluation

DashScope cloud ASR model `qwen-audio-3.1-asr-flash` (HTTP synchronous
multimodal-generation endpoint; audio inlined as a base64 data URI, context as
an `input_text` message before the audio message).

## Files

| file | role |
|---|---|
| `infer_contextasr_ctxless.py` | standalone inference, ctxless setting (plain transcription prompt) |
| `infer_contextasr_coarse.py` | standalone inference, coarse_grained_ctx setting (domain label in prompt) |
| `infer_contextasr_fine.py` | standalone inference, fine_grained_ctx setting (domain label + entity list) |
| `infer_contextasr_context_error.py` | standalone inference, context_error setting (fine template + polluted entity list from `--input` jsonl) |
| `compute_wer.py` / `compute_ne_wer.py` / `compute_ne_fnr.py` | metric entry points (forward to `../kit/run_official_metrics.py`) |

Each inference script is fully self-contained (stdlib + `requests`): open one
file, see everything it does for its setting. Prompts are the ContextASR paper's
originals (verbatim except "English audio" -> "Chinese audio").

## Setup

```bash
bash setup.sh                       # creates .venv in this folder
export DASHSCOPE_API_KEY=sk-...     # or put it in a .api_key file next to these scripts
# optional: export DASHSCOPE_BASE_URL=... if your account uses a workspace-specific domain
```

## Run (per setting)

```bash
.venv/bin/python infer_contextasr_ctxless.py \
    --bench_root /path/to/ContextASR-Speech_Mandarin.jsonl \
    --out results/ctxless/predictions.jsonl --limit 2     # smoke test
# full run: drop --limit (15,498 utterances; --workers 16 stays well under the 600 RPM cap)
```

Predictions resume per key (last record wins); the script exits 1 if any record
errored. `wav.scp` / `ref.txt` snapshots are written next to `--out`.

## Score (official caliber)

```bash
.venv/bin/python compute_wer.py --pred results/ctxless/predictions.jsonl \
    --bench_root /path/to/ContextASR-Speech_Mandarin.jsonl
# compute_ne_wer.py / compute_ne_fnr.py identically; add --no_normalize for the
# strictly-native official protocol (numbers then are NOT comparable to the table below)
```

## Reproduction results (2026-10, full 15,498 utts, normalized protocol)

| setting | WER | NE-WER | NE-FNR |
|---|---|---|---|
| fine_grained_ctx | 1.23 | 9.24 | 9.70 |
| coarse_grained_ctx | 1.22 | 9.24 | 9.63 |
| ctxless | 1.22 | 9.21 | 9.65 |
| context_error | 1.22 | 9.25 | 9.70 |

(contextless raw-protocol WER for reference: 4.33 — the digit-ITN gap explained
in `../kit/README.md`.)

Finding: **no context gain** — all three settings within ±0.1pp. The model's
base accuracy is near saturation on this benchmark, and the API's `input_text`
channel acts as a recognition bias rather than an instruction channel. The
context_error result (polluted entity list, WER unchanged at 1.22) shows the
model is also **not misled by wrong context** — it ignores the injected
near-homophone entities rather than following them.
