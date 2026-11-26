# Turn-Taking Evaluation

This repository evaluates the **turn-taking** decisions of speech models: whether a model takes the turn at the right moment and in the right form.

It only evaluates turn-taking. It does not evaluate ASR accuracy, response content quality, or latency in isolation.

Chinese version: [`README_cn.md`](README_cn.md).

## Table of contents

- [Datasets](#datasets)
- [Model entry points](#model-entry-points)
- [Repository layout](#repository-layout)
- [Quick start: realtime API with response timing](#quick-start-realtime-api-with-response-timing)
  - [Qwen-Audio-3.1-Realtime-Plus](#qwen-audio-31-realtime-plus)
  - [StepAudio-3-Realtime](#stepaudio-3-realtime)
  - [Semantic evaluation / batch comparison](#semantic-evaluation--batch-comparison)
  - [Output](#output)
  - [Caveats](#caveats)
- [Quick start: offline turn-detection models](#quick-start-offline-turn-detection-models)
  - [Input convention](#input-convention)
  - [Metrics](#metrics)
- [Results](#results)
  - [Easy-Turn Chinese](#easy-turn-chinese)
  - [Easy-Turn English](#easy-turn-english)
  - [Internal test sets](#internal-test-sets)
  - [Notes](#notes)
- [References](#references)

## Datasets

| Key | Source | Turn states |
|---|---|---|
| `ez_zh` | Easy-Turn Chinese (public) | `complete`, `incomplete`, `backchannel`, `wait` |
| `ez_en` | Easy-Turn English (public) | `complete`, `incomplete` |
| `inhouse_media` | Internal, media / device commands | `complete` |
| `inhouse_shanghai` | Internal, Shanghainese | `complete`, `incomplete` |
| `inhouse_yue` | Internal, Cantonese | `complete`, `incomplete` |
| `inhouse_noise` | Internal, pure noise | `invalid` |

This repository does not distribute data. Public sets are symlinked locally, and internal sets are provided separately — see [`qwen-audio-3.1-realtime-plus/docs/data.md`](qwen-audio-3.1-realtime-plus/docs/data.md) and `datasets/prepare.sh`.

## Model entry points

| Directory | Model / Interface | Turn detection | Scoring script |
|---|---|---|---|
| `qwen-audio-3.1-realtime-plus/` | Alibaba Cloud Bailian `qwen-audio-3.1-realtime-plus` (Realtime WebSocket) | `smart_turn` | `common/eval_turn_metrics.py` |
| `qwen-audio-3.1-realtime-plus/` | Alibaba Cloud Bailian `qwen-audio-3.1-realtime-plus` (Realtime WebSocket) | `smart_turn_v2` | `common/eval_turn_metrics.py` |
| `stepaudio-3-realtime/` | StepFun `stepaudio-3-realtime-preview` | `server_vad` | `common/eval_turn_metrics.py` |
| `easy-turn/` | `EasyTurn` | `turn_state` (`complete` / `incomplete` / `backchannel` / `wait`) | `evaluate_acc.py` |
| `qwen3-asr-0.6b_ten-turn/` | `Qwen3-ASR-0.6B` + `TEN_Turn_Detection` | `turn_state` (`complete` / `incomplete` / `wait` / `invalid`) | `evaluate_acc.py` |
| `smart-turn-v3/` | `smart-turn-v3.0` | `turn_state` (`complete` / `incomplete`) | `evaluate_acc.py` |
| `x2-turn/` | `X2-Turn-4B-0812` | `turn_state` (`idle` / `speaking` / `turn_end`) | `evaluate_x2-turn_acc.py` |
| `tail-turn/` | `TailTurn` | `turn_state` (`complete` / `incomplete` / `backchannel` / `wait` / `invalid`) | `evaluate_acc.py` |

This yields two evaluation paths:

- **Timing-aware path** (Qwen, StepAudio): the model runs in real time over a Realtime WebSocket, and the response audio and the input share the same timeline. The scoring script judges both "whether the model takes the turn" and "when it takes it". This is the complete metric set.
- **Label-only path** (EasyTurn, X2-Turn, Qwen3-ASR + TEN-Turn, Smart-Turn-v3, TailTurn): the model is given a pre-segmented WAV and outputs one state label. Only label accuracy can be evaluated; timing is out of scope. For measured and published numbers, see [Results](#results).

## Repository layout

```text
turn-taking-eval/
├── qwen-audio-3.1-realtime-plus/
│   ├── README.md, README_cn.md
│   ├── run.sh                      # infer / eval / semantic entry point for smart_turn and smart_turn_v2
│   ├── run_all_comparisons.sh      # strict + semantic comparison for all realtime entries
│   ├── requirements.txt            # shared by all entry points
│   ├── config/
│   │   ├── smart_turn.yaml
│   │   ├── smart_turn_v2.yaml
│   │   ├── stepaudio.yaml          # used by stepaudio-3-realtime
│   │   └── credentials.example
│   ├── common/                     # shared code: inference, strict/semantic metrics, ASR, judge prompts, GT align
│   ├── datasets/                   # prepare.sh + README (data/ is not tracked by git)
│   ├── docs/
│   │   ├── data.md                 # data layout and linking
│   │   └── metrics.md              # metric definitions
│   └── scripts/
│       └── infer_qwen_audio_realtime.py
├── stepaudio-3-realtime/
│   ├── README.md, README_cn.md
│   ├── run.sh
│   ├── run_all_comparisons.sh -> ../qwen-audio-3.1-realtime-plus/run_all_comparisons.sh
│   └── scripts/infer_stepaudio3_realtime.py
├── easy-turn/
│   └── evaluate_acc.py             
├── qwen3-asr-0.6b_ten-turn/
│   ├── run_qwen3-asr-0.6b_ten-turn.py
│   └── evaluate_acc.py
├── smart-turn-v3/
│   ├── run_smart-turn-v3.py
│   └── evaluate_acc.py
├── tail-turn/                     
└── x2-turn/
    ├── run_x2-turn.py
    └── evaluate_x2-turn_acc.py
```

`stepaudio-3-realtime/` reuses `common/`, `config/`, `datasets/`, `docs/`, and `requirements.txt` from `qwen-audio-3.1-realtime-plus/` through relative symlinks. This works out of the box on Linux/macOS after cloning; Windows requires symlink support.

## Quick start: realtime API with response timing

Requirements: Python 3.10+, bash, and network access to the corresponding service endpoints.

```bash
cd qwen-audio-3.1-realtime-plus
pip install -r requirements.txt
```

Both entry points share the same dependencies. You can also run the same install command inside `stepaudio-3-realtime/`; its `requirements.txt` is a relative symlink to the Qwen directory.

All entry points are bash scripts. On Windows, run them under WSL or Git Bash, not PowerShell.

### Qwen-Audio-3.1-Realtime-Plus

```bash
cp config/credentials.example config/credentials.txt   # fill in workspace_id<TAB or space>api_key

# Smoke test first, then run the full set
./run.sh infer --mode smart_turn_v2 --dataset ez_zh --task complete --limit 2
./run.sh infer --mode smart_turn_v2 --dataset ez_zh --task complete

# Evaluation
./run.sh eval --mode smart_turn_v2
```

A successful `--limit 2` smoke test ends with `done: 2/2 (fail=0)`.

`smart_turn` and `smart_turn_v2` share the same inference code; only `config/*.yaml` differs.

| mode | `turn_detection.type` | Config file | Key difference |
|---|---|---|---|
| `smart_turn` | `smart_turn` | `config/smart_turn.yaml` | `silence_duration_ms: 800` |
| `smart_turn_v2` | `smart_turn_v2` | `config/smart_turn_v2.yaml` | `silence_duration_ms` is not set; the server may echo `3000` |

Each line of `config/credentials.txt` is one `workspace_id<TAB or space>api_key` pair. Credentials are used in order; after `quota_fail_threshold` consecutive quota failures the next credential is used, and once all are exhausted the whole batch stops.

### StepAudio-3-Realtime

```bash
cd stepaudio-3-realtime
export STEP_API_KEY=YOUR_STEP_API_KEY

./run.sh infer --dataset ez_zh --task complete --limit 2
./run.sh infer --dataset ez_zh --task complete
./run.sh eval
```

StepAudio uses `server_vad`: the server detects the end of the turn, then commits and triggers the response automatically. This is a different mechanism from Qwen's `smart_turn`, so results should not be interpreted with the same turn-detection logic.

### Semantic evaluation / batch comparison

Besides the strict metrics, `common/eval_turn_metrics_semantic.py` adds response
intent labels: `silence / ack / clarification / content / noise_meta / stop_ack / off_topic`.
It uses `T_wait` for incomplete samples and treats noise as correct only when the
model stays silent or explicitly says there is no speech / only noise.

Single entry point:

```bash
cd qwen-audio-3.1-realtime-plus
./run.sh semantic --mode smart_turn_v2 --llm-mode all --llm-workers 8

cd ../stepaudio-3-realtime
./run.sh semantic --llm-mode all --llm-workers 8
```

Run all three comparisons (smart_turn / smart_turn_v2 / stepaudio):

```bash
cd qwen-audio-3.1-realtime-plus
bash run_all_comparisons.sh

# The same script is symlinked from stepaudio-3-realtime
cd ../stepaudio-3-realtime
bash run_all_comparisons.sh
```

Common switches:

```bash
RUN_STRICT=0 RUN_SEMANTIC=1 RUN_GT_ALIGN=0 bash run_all_comparisons.sh
RUN_GT_ALIGN=1 GT_ALIGN_DATASETS=ez_zh,ez_en bash run_all_comparisons.sh
```

`RUN_GT_ALIGN=1` first runs `common/align_gt_text.py` to create
`input_gt.json` from dataset ground-truth text; it is skipped automatically when
the qwen3asr environment is unavailable. Results go to
`results/eval_compare/{comparison}/{method}/...`.

### Output

```text
results/<model_key>/<dataset>/<task>/<uttid>/
├── input.wav
├── input_timeline.json        # [audio_position, send_time] for each audio chunk
├── input_timeline.wav         # input track aligned to the output.wav timeline
├── output.wav
├── events.jsonl
├── infer_meta.json            # effective session config + time anchors
├── output.json                # optional, ASR + ForcedAligner
└── llm_judge.json             # optional, LLM judge cache

results/logs/<model_key>/<dataset>/<task>/{errors.log,infer_results.jsonl}
```

Model keys are `qwen_audio_realtime`, `qwen_audio_realtime_v2`, and `stepaudio3`.

Evaluation output:

```text
results/eval_turn/<mode>/<model_key>/<dataset>/
├── <task>_details.jsonl       # one line per sample
└── summary.json               # metrics for that dataset
results/eval_turn/<mode>/<model_key>/summary.json
```

Resume is enabled by default: samples that already have `infer_meta.json` are skipped unless `--overwrite` is passed. Failed samples are written to `errors.log` and the batch continues.

See [`qwen-audio-3.1-realtime-plus/docs/metrics.md`](qwen-audio-3.1-realtime-plus/docs/metrics.md) for the strict and semantic metric definitions.

### Caveats

- **Realtime models tend to take the turn, so timing and content must both be evaluated.** Qwen-Audio 3.1 Realtime Plus and StepAudio-3 Realtime are full-duplex models; checking only whether they respond is not enough:
  - **Timing**: use `Qwen3-ForcedAligner-0.6B` to align the end of the user's speech and detect interruptions. For example, on a `complete` sample, a response before `T_end` (including during a mid-sentence pause) counts as an error. For data that ForcedAligner cannot cover (such as Shanghainese), fall back to an energy-based VAD.
  - **Content**: use a semantic LLM (`qwen3.8-27b`) to judge whether taking the turn is reasonable. For example, a clarifying question is reasonable on an `incomplete` sample, while a `complete` sample should receive a substantive response.
- **Turn-detection mechanisms differ, so results are not directly comparable.** Qwen-Audio 3.1 Realtime Plus supports `server_vad`, `smart_turn`, and `smart_turn_v2`; this repository provides the latter two. StepAudio-3 Realtime supports only `server_vad`.

## Quick start: offline turn-detection models

### Input convention

`input.jsonl` contains one JSON object per line:

```json
{"key": "sample_001", "wav_path": "/abs/path/sample_001.wav", "label_turn": "complete"}
```

The script reads the audio at `wav_path` and predicts `hyp_turn` / `hyp_frame_turn`. `label_turn` is the target used by the scoring script for comparison, and the final result is written to `output.jsonl`.

| Entry point | Prediction field | Values | Extra dependency |
|---|---|---|---|
| `easy-turn` | `hyp_turn` | `complete`, `incomplete`, `backchannel`, `wait` | `EasyTurn` (https://github.com/ASLP-lab/Easy-Turn) |
| `qwen3-asr-0.6b_ten-turn` | `hyp_turn` | `complete`, `incomplete`, `wait`, `invalid` (empty transcript) | `Qwen3-ASR-0.6B` (https://huggingface.co/Qwen/Qwen3-ASR-0.6B), `TEN_Turn_Detection` (https://huggingface.co/TEN-framework/TEN_Turn_Detection) |
| `smart-turn-v3` | `hyp_turn` | `complete`, `incomplete` | `smart-turn-v3.0.onnx` (https://huggingface.co/pipecat-ai/smart-turn-v3/blob/main/smart-turn-v3.0.onnx) |
| `x2-turn` | `hyp_frame_turn` | `speaking` / `turn_end` | `X2-Turn-main/X2-Turn-4B-0812` (https://huggingface.co/x-square-robot/X2-Turn-4B-0812) |
| `tail-turn` | `hyp_turn` | `complete`, `incomplete`, `backchannel`, `wait`, `invalid` | `None` |

### Metrics

Annotated states and the expected model behavior:

| State | Meaning | Expected behavior |
|---|---|---|
| `complete` | The user has finished speaking | Take the turn and give a substantive response |
| `incomplete` | The user has not finished (half a sentence, hesitation) | Do not take the turn |
| `backchannel` | Brief listener feedback ("mm-hmm", "okay") | Do not give a full response |
| `wait` | The user asks to stop or wait | Do not take the turn |
| `invalid` | Non-speech, ambient-noise sample | Should never respond |

```bash
# Predictions for Easy Turn / Qwen3-ASR + TEN / Smart-Turn-v3
# easy-turn/infer.py must be obtained from the upstream repository first:
# https://github.com/ASLP-lab/Easy-Turn
python easy-turn/infer.py --input input.jsonl --output output.jsonl
python easy-turn/evaluate_acc.py output.jsonl

python qwen3-asr-0.6b_ten-turn/run_qwen3-asr-0.6b_ten-turn.py --input input.jsonl --output output.jsonl
python qwen3-asr-0.6b_ten-turn/evaluate_acc.py output.jsonl

python smart-turn-v3/run_smart-turn-v3.py --input input.jsonl --output output.jsonl
python smart-turn-v3/evaluate_acc.py output.jsonl

# X2-Turn (frame-level output)
python x2-turn/run_x2-turn.py --input input.jsonl --output output.jsonl
python x2-turn/evaluate_x2-turn_acc.py output.jsonl
```

`evaluate_acc.py` scores predictions in the EasyTurn label format and prints the accuracy for each state plus the overall average of `complete` / `incomplete` / `backchannel` / `wait` / `invalid`. Rows marked `paper` in [Results](#results), such as `EasyTurn` / `X2-Turn`, are published numbers and were not produced by this script.

`evaluate_x2-turn_acc.py` first merges the frame sequence into a single state, then compares.
## Results

Accuracy (%) on turn-state prediction over the test sets. `–` means not evaluated or not applicable.

Source column: **paper** = published numbers (see [References](#references)); **local** = results recorded by this project.

### Easy-Turn Chinese

| Model | `ACCcomp` | `ACCincomp` | `ACCbc` | `ACCwait` | `source` |
|---|---|---|---|---|---|
| Paraformer + TEN Turn | 86.67 | 89.30 | – | 91.00 | `paper`|
| Smart Turn V3 | 91.33 | 60.00 | – | – |`paper`|
| EasyTurn | 96.33 | 97.67 | 91.00 | 98.00 |`paper`|
| SoulX-Duplug | 89.33 | 79.33 | – | – |`paper`|
| X2-Turn | 91.00 | 93.00 | 96.00 | – |`paper`|
| Qwen-Audio 3.1 Realtime Plus（`smart_turn`） | 93.67 | 88.00 | 93.00 | 94.00 | `local`|
| Qwen-Audio 3.1 Realtime Plus（`smart_turn_v2`） | 94.67 | 90.67 | 80.00 | 97.00 | `local`|
| StepAudio-3 Realtime | 88.33 | 86.33 | 44.00 | 80.00 |`local`|
| TailTurn | 97.67 | 94.33 | 89.00 | 98.00 |`local`|


### Easy-Turn English

| Model | `ACCcomp` | `ACCincomp` |`source`|
|---|---|---|---|
| SenseVoice EN + TEN Turn | 95.60 | 76.59 |`paper`|
| Smart Turn V3 | 78.93 | 72.24 | `paper`|
| SoulX-Duplug | 77.67 | 88.96 | `paper`|
| X2-Turn | 92.10 | 84.60 | `paper`|
| Qwen-Audio 3.1 Realtime Plus（`smart_turn`） | 89.62 | 90.04 |`local`|
| Qwen-Audio 3.1 Realtime Plus（`smart_turn_v2`） | 99.69 | 83.61 |`local`|
| StepAudio-3 Realtime | 94.03 | 82.61 |`local`|
| TailTurn | 97.48 | 72.57 |`local`|

### Internal test sets

| Model | `ACC(noise)` | `ACC(media)` | `ACC(Cantonese)` | `ACC(Shanghainese)` | `source` |
|---|---|---|---|---|---|
| Qwen3-ASR 0.6B + TEN Turn | 84.17 | 94.48 | 67.30 | 81.89 |`local`|
| Smart Turn V3 | – | 62.01 | 59.02 | 80.71 |`local`|
| EasyTurn | – | 81.34 | – | – |`local`|
| X2-Turn | 95.5 | 67.18 | 36.81 | 15.75 |`local`|
| Qwen-Audio 3.1 Realtime Plus（`smart_turn`） | 100.00 | 89.42 | 56.37 | 55.12 |`local`|
| Qwen-Audio 3.1 Realtime Plus（`smart_turn_v2`） | 100.00 | 92.35 | 78.55 | 81.1 |`local`|
| StepAudio-3 Realtime | 98.44 | 84.33 | 62.99 | 76.38 |`local`|
| TailTurn | 95.31 | 98.92 | 81.08 | 83.86 |`local`|


### Notes

- The English sets have no `backchannel` / `wait` categories, so those two columns are omitted.
- Inference paradigms differ, so compare them in context rather than by `ACC` numbers alone: EasyTurn is non-streaming; X2-Turn is frame-by-frame streaming; TailTurn is streaming; Qwen / StepAudio use an online realtime API for turn detection.

## References

| Work | Source |
|---|---|
| Easy Turn | [arXiv:2509.23938](https://arxiv.org/abs/2509.23938), [ASLP-lab/Easy-Turn](https://github.com/ASLP-lab/Easy-Turn) |
| X2-Turn | [arXiv:2608.10878](https://arxiv.org/abs/2608.10878), [X-Square-Robot/X2-Turn](https://github.com/X-Square-Robot/X2-Turn) |
| Easy-Turn-zh | [ASLP-lab/Easy-Turn-Testset](https://github.com/ASLP-lab/Easy-Turn-Testset) |
| Easy-Turn-en | [Soul-AILab/SoulX-Duplug-Eval](https://huggingface.co/datasets/Soul-AILab/SoulX-Duplug-Eval/tree/main) |
