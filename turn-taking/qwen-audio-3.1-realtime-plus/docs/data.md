# Data

## Directory

```text
qwen-audio-3.1-realtime-plus/datasets/
├── README.md
├── prepare.sh
└── data/                 # local data, ignored by git
```

`stepaudio-3-realtime/datasets` is a relative symlink to this directory:

```text
stepaudio-3-realtime/datasets -> ../qwen-audio-3.1-realtime-plus/datasets
```

## Public data

- Easy-Turn Chinese: `datasets/data/Easy-Turn-Testset/testset`
- Easy-Turn English: `datasets/data/SoulX-Duplug-Eval/Easy-Turn-Testset-en`
- SoulX-Duplug: follow the official repository/dataset instructions

The repository does not redistribute public datasets.

## In-house data

```text
datasets/data/inhouse/
├── asr_test_199_zhongping
├── asr_test_86_shanghaihua
├── asr_test_wsyue_short
└── gsr_noise
```

In-house data is not distributed. If the data already exists locally:

```bash
cd /path/to/turn-taking-eval/qwen-audio-3.1-realtime-plus
./datasets/prepare.sh /path/to/old/duplex_eval/dataset /path/to/inhouse_data
```

This creates:

```text
datasets/data/Easy-Turn-Testset -> <source>/Easy-Turn-Testset
datasets/data/SoulX-Duplug-Eval -> <source>/SoulX-Duplug-Eval
datasets/data/inhouse         -> <inhouse_data>
```

Do not commit `datasets/data/`, audio, transcripts, or evaluation outputs.

## Output data

Inference output defaults to:

```text
qwen-audio-3.1-realtime-plus/results/
stepaudio-3-realtime/results/
```

Each sample directory may contain:

- `input.wav`
- `input_timeline.json`
- `input_timeline.wav`
- `output.wav`
- `events.jsonl`
- `infer_meta.json`
- optional `output.json` (ASR + ForcedAligner)
- optional `llm_judge.json` (LLM judge cache)

These directories are not committed.
