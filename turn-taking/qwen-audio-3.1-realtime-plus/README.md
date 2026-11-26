# Qwen-Audio-3.1-Realtime-Plus

Turn-taking evaluation entry point for Alibaba Cloud Bailian Qwen-Audio-Realtime.

The same inference code supports two turn-detection modes:

| Mode | `turn_detection` | Config |
|---|---|---|
| `smart_turn` | `smart_turn` | `config/smart_turn.yaml` |
| `smart_turn_v2` | `smart_turn_v2` | `config/smart_turn_v2.yaml` |

## Layout

```text
qwen-audio-3.1-realtime-plus/
├── README_cn.md
├── run.sh
├── config/
│   ├── smart_turn.yaml
│   ├── smart_turn_v2.yaml
│   ├── stepaudio.yaml
│   └── credentials.example
├── common/
│   ├── infer_common.py
│   ├── eval_turn_metrics.py
│   ├── eval_turn_metrics_semantic.py   # semantic intent metrics
│   ├── turn_judge_prompts.py
│   ├── turn_judge_prompts_semantic.py
│   ├── gt_text_utils.py                # load dataset-side ground-truth text
│   ├── align_gt_text.py                # GT text -> input_gt.json (no ASR)
│   ├── asr_qwen3.py
│   ├── judge_proxy.py
│   └── backfill_input_wav.py
├── datasets/
├── docs/
└── scripts/
    └── infer_qwen_audio_realtime.py
```

## Credentials

```bash
cp config/credentials.example config/credentials.txt
```

Format:

```text
workspace_id<TAB or space>api_key
```

Multiple lines are allowed; credentials are used in order and rotated after quota failures.

## Run

```bash
# smart_turn
./run.sh infer --mode smart_turn --dataset ez_zh --task complete

# smart_turn_v2
./run.sh infer --mode smart_turn_v2 --dataset ez_zh --task complete

# Smoke test
./run.sh infer --mode smart_turn_v2 --dataset ez_zh --task complete --limit 2
```

Available datasets:

- `ez_zh`
- `ez_en`
- `inhouse_media`
- `inhouse_shanghai`
- `inhouse_yue`
- `inhouse_noise`

## Output

```text
results/qwen_audio_realtime/       # smart_turn
results/qwen_audio_realtime_v2/    # smart_turn_v2
```

Each sample directory contains:

- `input.wav`
- `input_timeline.json`
- `input_timeline.wav`
- `output.wav`
- `events.jsonl`
- `infer_meta.json`

## Evaluation

```bash
./run.sh eval --mode smart_turn
./run.sh eval --mode smart_turn_v2
```

Default output:

```text
results/eval_turn/smart_turn/
results/eval_turn/smart_turn_v2/
```

Options:

```bash
# LLM judge only for ambiguous samples
./run.sh eval --mode smart_turn_v2 --llm-mode ambiguous

# LLM judge for every response
./run.sh eval --mode smart_turn_v2 --llm-mode all --llm-workers 8

# Run ASR + ForcedAligner first
./run.sh eval --mode smart_turn_v2 --run-asr
```

### Semantic evaluation

`eval_turn_metrics_semantic.py` adds response-intent labels on top of strict
timing metrics:

- intents: `silence / ack / clarification / content / noise_meta / stop_ack / off_topic`
- `incomplete`: waiting time is the primary gate; `ack / clarification / content`
  after `T_wait` count as correct, with an additional weighted score
- `noise`: no response, or an explicit "no speech / noise" acknowledgment is correct;
  the exact noise type is not required
- `T_wait`: calibrated per model × dataset from complete responses; falls back to `3.0s`

```bash
# Full LLM judge
./run.sh semantic --mode smart_turn_v2 --llm-mode all --llm-workers 8

# Only ambiguous samples
./run.sh semantic --mode smart_turn_v2 --llm-mode ambiguous

# Rules only
./run.sh semantic --mode smart_turn_v2 --llm-mode off
```

Default output:

```text
results/eval_turn_semantic/smart_turn/
results/eval_turn_semantic/smart_turn_v2/
```

Compare smart_turn / smart_turn_v2 / stepaudio in one run:

```bash
bash run_all_comparisons.sh
```

### GT text alignment (avoid ASR affecting the user-end time)

`align_gt_text.py` reads dataset-side ground-truth text, runs
Qwen3-ForcedAligner, and writes `input_gt.json`. It does not run ASR.
The semantic evaluator prefers it in this order:

```text
input_gt.json  >  input.json  >  VAD
```

```bash
/path/to/qwen3asr/bin/python common/align_gt_text.py \
  --config config/smart_turn_v2.yaml \
  --infer-root results/qwen_audio_realtime_v2 \
  --model-key qwen_audio_realtime_v2 \
  --dataset ez_zh,ez_en
```

After rerunning semantic evaluation, details should show:

```text
input_alignment_source = gt_aligner
user_end_source        = gt_aligner
```

## ASR and LLM judge

- ASR + ForcedAligner: `common/asr_qwen3.py`; configure in the `asr` section.
- LLM judge prompts: `common/turn_judge_prompts.py`; configure in the `judge` section.
- Disable LLM judgment with `--llm-mode off`.

## Notes

- `smart_turn` and `smart_turn_v2` share one inference implementation; only the config differs.
- The server may echo additional `turn_detection` fields in `session.updated`; the effective config is stored in `infer_meta.json`.
- Do not commit `config/credentials.txt`, `results/`, or `datasets/data/`.
