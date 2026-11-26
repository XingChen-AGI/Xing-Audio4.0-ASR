# StepAudio-3-Realtime

Turn-taking evaluation entry point for StepAudio-3-Realtime.

StepAudio uses `server_vad`; this is not the same turn-detection mechanism as Qwen `smart_turn`.

## Layout

```text
stepaudio-3-realtime/
├── README.md
├── README_cn.md
├── run.sh
├── common -> ../qwen-audio-3.1-realtime-plus/common
├── config -> ../qwen-audio-3.1-realtime-plus/config
├── datasets -> ../qwen-audio-3.1-realtime-plus/datasets
├── docs -> ../qwen-audio-3.1-realtime-plus/docs
├── requirements.txt -> ../qwen-audio-3.1-realtime-plus/requirements.txt
└── scripts/
    └── infer_stepaudio3_realtime.py
```

Shared code, configs, and data notes are referenced through relative symlinks.

## API key

```bash
export STEP_API_KEY=YOUR_STEP_API_KEY
```

## Run

```bash
./run.sh infer --dataset ez_zh --task complete
./run.sh infer --dataset ez_zh --task complete --limit 2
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
results/stepaudio3/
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
./run.sh eval
```

Default output:

```text
results/eval_turn/
```

Options:

```bash
./run.sh eval --llm-mode ambiguous
./run.sh eval --llm-mode all --llm-workers 8
./run.sh eval --run-asr
```

Semantic metrics:

```bash
./run.sh semantic --llm-mode all --llm-workers 8
```

Default output is `results/eval_turn_semantic/`; prompts and the GT alignment
script are shared with the Qwen entry point.

The all-comparison script is available through a symlink:

```bash
bash run_all_comparisons.sh
```

This runs `../qwen-audio-3.1-realtime-plus/run_all_comparisons.sh`.

## Notes

- StepAudio `server_vad` commits and triggers responses after the server detects end of speech.
- Do not interpret StepAudio results as if they used Qwen `smart_turn_v2`.
- Do not commit `results/`, `datasets/data/`, audio, or transcripts.
