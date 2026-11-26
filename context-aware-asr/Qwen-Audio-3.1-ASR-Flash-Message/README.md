# Qwen-Audio-3.1-ASR-Flash-Message — ContextASR-Speech_Mandarin

DashScope ASR API `qwen-audio-3.1-asr-flash-message` (WebSocket duplex
`run-task` protocol): audio as PCM16/16k/mono binary stream (100 ms chunks);
context via `payload.input.context` (message-style `input_text`).
`keep_dialect=False` / `disfluency_removal_enabled=False` match the bare
transcription protocol of the HTTP flash variant.

## Files

| file | setting |
|---|---|
| `infer_contextasr_ctxless.py` | plain transcription prompt |
| `infer_contextasr_coarse.py` | domain label in prompt |
| `infer_contextasr_fine.py` | domain label + entity list |
| `infer_contextasr_context_error.py` | fine template + polluted entity list (needs `--input`) |
| `compute_wer.py` / `compute_ne_wer.py` / `compute_ne_fnr.py` | metric entry points |

Each inference script is standalone (stdlib + `websocket-client`); prompts are
identical to the HTTP flash variant. Audio must be 16 kHz / mono / 16-bit wav.

## Setup

```bash
bash setup.sh                       # creates .venv in this folder
export DASHSCOPE_API_KEY=sk-...     # or a .api_key file next to these scripts
# optional: export DASHSCOPE_WS_ENDPOINT=... for a workspace-specific domain
```

## Run

```bash
.venv/bin/python infer_contextasr_ctxless.py \
    --bench_root /path/to/ContextASR-Speech_Mandarin.jsonl \
    --out results/ctxless/predictions.jsonl --limit 2     # smoke test first
# full run: drop --limit; on transient WS errors retry with --workers 8
```

`context_error` additionally takes the variant manifest:

```bash
.venv/bin/python infer_contextasr_context_error.py \
    --input /path/to/context_error_infer_input.jsonl \
    --bench_root /path/to/ContextASR-Speech_Mandarin.jsonl \
    --out results/context_error/predictions.jsonl
```

Predictions resume per key (last record wins); the script exits 1 on any error.

## Score

```bash
.venv/bin/python compute_wer.py --pred results/ctxless/predictions.jsonl \
    --bench_root /path/to/ContextASR-Speech_Mandarin.jsonl
# compute_ne_wer.py / compute_ne_fnr.py identically
```

## Expected results (normalized protocol)

| setting | WER | NE-WER | NE-FNR |
|---|---|---|---|
| fine_grained_ctx | 2.89 | 10.46 | 10.66 |
| coarse_grained_ctx | 2.98 | 10.60 | 10.61 |
| ctxless | 3.01 | 10.55 | 10.75 |
| context_error | not yet measured | | |
