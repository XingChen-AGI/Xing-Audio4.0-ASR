# ContextASR-Speech_Mandarin — Open API Evaluation Kit

Transparent, standardized evaluation of commercial/open ASR APIs on the
[ContextASR-Bench](https://github.com/MrSupW/ContextASR-Bench) Speech_Mandarin
subset (paper: [arXiv 2507.05727](https://arxiv.org/abs/2507.05727),
dataset: [HF MrSupW/ContextASR-Bench](https://huggingface.co/datasets/MrSupW/ContextASR-Bench)).

Each model directory is self-contained: three standalone inference scripts (one
per setting) plus three metric entry points. The shared `kit/` holds the
preprocessing tools and the **official evaluation code, vendored byte-identical**
from the ContextASR-Bench repository (MIT license, see `kit/evaluation/LICENSE`).

## Layout

```
context/
├── .gitignore                  # one gitignore covers all model folders
├── kit/                        # shared tools (model-agnostic): cn_tn.py,
│                               # postprocess_codeswitching.py, run_official_metrics.py,
│                               # evaluation/ (official code, do not modify)
├── Qwen-Audio-3.1-ASR-Flash/             # public DashScope API (HTTP)
├── Qwen-Audio-3.1-ASR-Flash-Message/     # public DashScope API (WebSocket duplex)
└── <Model-N>/                  # one directory per model/API — fully self-contained:
    ├── README.md / setup.sh / requirements.txt / .env.example   # env bootstrap
    ├── infer_contextasr_ctxless.py / _coarse.py / _fine.py / _context_error.py  # standalone inference
    └── compute_wer.py / compute_ne_wer.py / compute_ne_fnr.py   # metric entry points
```

All models follow the same three-setting protocol; the injection form follows
each API's own context mechanism (paper prompts via `input_text` for the
DashScope models; structured prompt + hotwords fields for GSR2.0-ASR).

## The three settings

Following the ContextASR paper's protocol (prompts designed for Qwen2.5-Omni,
taken verbatim with the single modification "English audio" -> "Chinese audio"):

| setting | prompt content |
|---|---|
| `fine_grained_ctx` | domain label + entity list (the paper's context setting) |
| `coarse_grained_ctx` | domain label only |
| `ctxless` | plain transcription instruction (no context) |
| `context_error` | fine-grained variant with phonetically similar WRONG entities injected into the entity list (correct and polluted entities coexist) — probes robustness to wrong context. **Derived variant** (not in the official HF dataset): the polluted jsonl is distributed alongside this kit; each `infer_contextasr_context_error.py` takes it via `--input` and joins audio/reference from `--bench_root` by key. |

## Quick start

```bash
# download ContextASR-Speech_Mandarin (audio + ContextASR-Speech_Mandarin.jsonl)
# from https://huggingface.co/datasets/MrSupW/ContextASR-Bench, then:

cd Qwen-Audio-3.1-ASR-Flash
bash setup.sh                       # creates .venv inside this model folder
export DASHSCOPE_API_KEY=sk-...     # see .env.example
.venv/bin/python infer_contextasr_ctxless.py \
    --bench_root /path/to/ContextASR-Speech_Mandarin.jsonl \
    --out results/ctxless/predictions.jsonl --limit 2        # smoke test first
.venv/bin/python infer_contextasr_ctxless.py ... (drop --limit)   # full run
.venv/bin/python compute_wer.py --pred results/ctxless/predictions.jsonl \
    --bench_root /path/to/ContextASR-Speech_Mandarin.jsonl
```

## Metrics protocol (official, with one important flag)

`compute_*.py` forward to `kit/run_official_metrics.py`, which runs the vendored
official chain (merge -> prepare -> calculate) and micro-aggregates:

- **WER** = Σ(I+D+S)/ΣT (character-level for Chinese)
- **NE-WER** = entity-level WER (fuzzy-matched hypothesis entities vs exact-matched reference entities)
- **NE-FNR** = 1 − ΣH/ΣT (entity false-negative rate)

**`--normalize` (default ON)** applies `kit/cn_tn.py` (Chinese text
normalization / digit ITN + uppercasing, single-file tool maintained in the
WeNet ecosystem ([wenet-e2e/wenet](https://github.com/wenet-e2e/wenet), Apache-2.0),
derived from the open-source
[chn_text_norm](https://github.com/Joee1995/chn_text_norm)) and
`kit/postprocess_codeswitching.py` before the official chain. Why: reference
transcripts write numbers in Chinese characters while ASR systems often emit
Arabic digits, and the official tokenizer does not convert digits. Measured
impact on the same model: **WER 1.22% (normalized) vs 4.33% (raw)**. Use
`--no-normalize` for the strictly-native official protocol — but then numbers
are not comparable with the reproduction tables below.

## Reproduction results (our measurements, 2026-10, all 15,498 utts)

| model | setting | WER | NE-WER | NE-FNR |
|---|---|---|---|---|
| Qwen-Audio-3.1-ASR-Flash | fine_grained_ctx | 1.23 | 9.24 | 9.70 |
| Qwen-Audio-3.1-ASR-Flash | coarse_grained_ctx | 1.22 | 9.24 | 9.63 |
| Qwen-Audio-3.1-ASR-Flash | ctxless | 1.22 | 9.21 | 9.65 |
| Qwen-Audio-3.1-ASR-Flash | context_error | 1.22 | 9.25 | 9.70 |
| Qwen-Audio-3.1-ASR-Flash-Message | fine_grained_ctx | 2.89 | 10.46 | 10.66 |
| Qwen-Audio-3.1-ASR-Flash-Message | coarse_grained_ctx | 2.98 | 10.60 | 10.61 |
| Qwen-Audio-3.1-ASR-Flash-Message | ctxless | 3.01 | 10.55 | 10.75 |

Notable finding: both API variants show **no context gain** on this benchmark
(all three settings within ±0.1pp) — their base accuracy is already near
saturation and `input_text` acts as a recognition-bias channel rather than an
instruction channel. See the paper for open-source models that do benefit.

## Adding a new model

1. Copy a model directory (Flash's is the simplest, HTTP-based).
2. Replace the `transcribe()` call with your API client; keep the three
   per-setting prompts **verbatim** so results stay comparable.
3. Keep the predictions jsonl schema (`key`, `setting`, `pred_text`, `error`)
   and the metric entry points work unchanged.

