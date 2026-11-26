# Doubao-录音文件识别-2.0 — ContextASR-Speech_Mandarin evaluation

Doubao (ByteDance Volcanoengine) cloud file-transcription model **SeedASR 2.0
standard** — resource `volc.seedasr.auc`, asynchronous submit/query protocol,
`X-Api-Key` auth (new console: one API key, no app-key/access-key pair).
Local audio is inlined as base64 `audio.data` (the official docs only
document `audio.url` for this endpoint; `audio.data` is accepted in practice).

## Context mapping (the API's native corpus field)

This API has **no free-text prompt channel**. Context goes through
`request.corpus.context` — a **JSON-serialized STRING**, not a nested object:

| setting | corpus.context (inner object) |
|---|---|
| `fine_grained_ctx` | `{"hotwords": [{"word": e}, ...], "context_type": "dialog_ctx", "context_data": [{"text": <domain_label>}]}` |
| `coarse_grained_ctx` | `{"context_type": "dialog_ctx", "context_data": [{"text": <domain_label>}]}` |
| `ctxless` | no `corpus` field at all |
| `context_error` | fine mapping with the polluted entity list as `hotwords` (from `--input`) |

- `hotwords` = the entity list, direct-pass (takes precedence over console
  hotword tables; API limit 5000 words).
- `context_data` = the domain label as a single text (the field is designed
  for dialog history or a scene description, newest first; API limit 800
  tokens / 20 rounds).
- `context_type: "dialog_ctx"` is the only documented value.
- `enable_itn` is sent as `true` (service default); the kit's `--normalize`
  (default ON) aligns digit formats with the Chinese-character references.
- `X-Api-Status-Code 20000003` `[Normal silence audio]` is a normal terminal
  state: recorded as `pred_text=""` with `error=""` and `silence=true`.

## Files

| file | role |
|---|---|
| `infer_contextasr_ctxless.py` | standalone inference, ctxless setting (no corpus) |
| `infer_contextasr_coarse.py` | standalone inference, coarse_grained_ctx setting (domain label in context_data) |
| `infer_contextasr_fine.py` | standalone inference, fine_grained_ctx setting (entity list as hotwords + domain label) |
| `infer_contextasr_context_error.py` | standalone inference, context_error setting (polluted entity list as hotwords, needs `--input`) |
| `compute_wer.py` / `compute_ne_wer.py` / `compute_ne_fnr.py` | metric entry points (forward to `../kit/run_official_metrics.py`) |

Each inference script is fully self-contained (stdlib + `requests`).

## Setup

```bash
bash setup.sh                       # creates .venv in this folder
export DOUBAO_API_KEY=...           # or put it in a .api_key file next to these scripts
```

## Run (per setting)

```bash
.venv/bin/python infer_contextasr_ctxless.py \
    --bench_root /path/to/ContextASR-Speech_Mandarin.jsonl \
    --out results/ctxless/predictions.jsonl --limit 2     # smoke test
# full run: drop --limit (15,498 utterances; default --workers 8 — submit and
# query share one concurrency quota, so keep it modest)
```

`context_error` additionally takes the variant manifest:

```bash
.venv/bin/python infer_contextasr_context_error.py \
    --input /path/to/context_error_infer_input.jsonl \
    --bench_root /path/to/ContextASR-Speech_Mandarin.jsonl \
    --out results/context_error/predictions.jsonl
```

Predictions resume per key (last record wins); the script exits 1 if any
record errored. `wav.scp` / `ref.txt` snapshots are written next to `--out`.

## Score (official caliber)

```bash
.venv/bin/python compute_wer.py --pred results/ctxless/predictions.jsonl \
    --bench_root /path/to/ContextASR-Speech_Mandarin.jsonl
# compute_ne_wer.py / compute_ne_fnr.py identically; --no_normalize for the
# strictly-native official protocol
```

## Expected results

All four settings: not yet measured on the full bench — run to populate.
