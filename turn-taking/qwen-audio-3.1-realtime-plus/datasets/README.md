# Datasets

This repository does **not** include datasets, audio, labels, or transcripts. Data must be downloaded or linked locally.

## Directory layout

```text
datasets/
├── README.md
├── prepare.sh
└── data/                 # local data, ignored by git
    ├── Easy-Turn-Testset/
    ├── SoulX-Duplug-Eval/
    └── inhouse/          # in-house data, not distributed
```

`stepaudio-3-realtime/datasets` is a relative symlink:

```text
stepaudio-3-realtime/datasets -> ../qwen-audio-3.1-realtime-plus/datasets
```

Both model entries therefore share the same data directory.

## Public data

### Easy-Turn

- Chinese: `ASLP-lab/Easy-Turn-Testset`
- English: `SoulX-Duplug-Eval/Easy-Turn-Testset-en`

Default paths:

```text
datasets/data/Easy-Turn-Testset/testset
datasets/data/SoulX-Duplug-Eval/Easy-Turn-Testset-en
```

### SoulX-Duplug

Follow the official SoulX-Duplug repository/dataset instructions if you need it for comparison.

## In-house data

`datasets/data/inhouse/` contains in-house data and is **not distributed**.

Default paths:

```text
datasets/data/inhouse/asr_test_199_zhongping
datasets/data/inhouse/asr_test_86_shanghaihua
datasets/data/inhouse/asr_test_wsyue_short
datasets/data/inhouse/gsr_noise
```

If you already have a local copy:

```bash
cd /path/to/turn-taking-eval/qwen-audio-3.1-realtime-plus
./datasets/prepare.sh /path/to/old/duplex_eval/dataset /path/to/inhouse_data
```

The script creates:

```text
datasets/data/Easy-Turn-Testset      -> <source>/Easy-Turn-Testset
datasets/data/SoulX-Duplug-Eval      -> <source>/SoulX-Duplug-Eval
datasets/data/inhouse                -> <inhouse_data>
```

Keep `data/` ignored by git.

## Licenses and privacy

- Follow each dataset's official license.
- Do not commit `input.wav`, `output.wav`, `events.jsonl`, ASR transcripts, or evaluation results.
- Do not upload in-house data to a public repository.
