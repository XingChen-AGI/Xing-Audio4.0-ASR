# Qwen-Audio-3.1-Realtime-Plus

阿里云百炼 Qwen-Audio Realtime 的 turn-taking 评测入口。

同一套推理代码支持两种判停模式：

| mode | turn_detection | config |
|---|---|---|
| `smart_turn` | `smart_turn` | `config/smart_turn.yaml` |
| `smart_turn_v2` | `smart_turn_v2` | `config/smart_turn_v2.yaml` |

## 目录

```text
qwen-audio-3.1-realtime-plus/
├── run.sh
├── config/
│   ├── smart_turn.yaml
│   ├── smart_turn_v2.yaml
│   ├── stepaudio.yaml          # 供 stepaudio 软连接使用
│   └── credentials.example
├── common/
│   ├── infer_common.py
│   ├── eval_turn_metrics.py
│   ├── eval_turn_metrics_semantic.py   # 语义意图口径（silence/ack/clarification/content…）
│   ├── turn_judge_prompts.py
│   ├── turn_judge_prompts_semantic.py
│   ├── gt_text_utils.py                # 读取数据集侧 GT 文本
│   ├── align_gt_text.py                # GT 文本 → input_gt.json（不跑 ASR）
│   ├── asr_qwen3.py
│   ├── judge_proxy.py
│   └── backfill_input_wav.py
├── datasets/
├── docs/
└── scripts/
    └── infer_qwen_audio_realtime.py
```

## 准备凭据

```bash
cp config/credentials.example config/credentials.txt
```

格式：

```text
workspace_id<TAB或空格>api_key
```

可以放多行；额度耗尽后按顺序切换。

## 运行

```bash
# smart_turn
./run.sh infer --mode smart_turn --dataset ez_zh --task complete

# smart_turn_v2
./run.sh infer --mode smart_turn_v2 --dataset ez_zh --task complete

# 冒烟
./run.sh infer --mode smart_turn_v2 --dataset ez_zh --task complete --limit 2
```

支持的 dataset：

- `ez_zh`
- `ez_en`
- `inhouse_media`
- `inhouse_shanghai`
- `inhouse_yue`
- `inhouse_noise`

## 输出

结果默认写到：

```text
results/qwen_audio_realtime/       # smart_turn
results/qwen_audio_realtime_v2/    # smart_turn_v2
```

每个样本目录包含：

- `input.wav`
- `input_timeline.json`
- `input_timeline.wav`
- `output.wav`
- `events.jsonl`
- `infer_meta.json`

## 评测

```bash
./run.sh eval --mode smart_turn
./run.sh eval --mode smart_turn_v2
```

默认输出：

```text
results/eval_turn/smart_turn/
results/eval_turn/smart_turn_v2/
```

可选：

```bash
# 只对可疑样本调用 LLM judge
./run.sh eval --mode smart_turn_v2 --llm-mode ambiguous

# 全部有回复样本调用 LLM judge
./run.sh eval --mode smart_turn_v2 --llm-mode all --llm-workers 8

# 先跑 ASR + ForcedAligner，再评测
./run.sh eval --mode smart_turn_v2 --run-asr
```

### 语义口径评测

`eval_turn_metrics_semantic.py` 在 strict 时机指标之外增加回复意图判断：

- 意图：`silence / ack / clarification / content / noise_meta / stop_ack / off_topic`
- `incomplete`：等待时间为主，`ack / clarification / content` 在 `T_wait` 之后算对，并输出加权分
- `noise`：无响应，或明确表示“没有语音 / 只有噪声”才算对，不要求说对噪声类型
- `T_wait`：按“模型 × 数据集”从 complete 样本自动校准；无法校准时回退 `3.0s`

```bash
# 全量 LLM judge
./run.sh semantic --mode smart_turn_v2 --llm-mode all --llm-workers 8

# 只对可疑样本 judge
./run.sh semantic --mode smart_turn_v2 --llm-mode ambiguous

# 纯规则
./run.sh semantic --mode smart_turn_v2 --llm-mode off
```

默认输出：

```text
results/eval_turn_semantic/smart_turn/
results/eval_turn_semantic/smart_turn_v2/
```

批量对比 smart_turn / smart_turn_v2 / stepaudio：

```bash
bash run_all_comparisons.sh
```

### GT 文本对齐（避免 ASR 影响用户结束时间）

`align_gt_text.py` 只读数据集侧 GT 文本，调用 Qwen3-ForcedAligner 生成
`input_gt.json`，不跑 ASR。semantic evaluator 会优先使用它：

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

重跑 semantic 后，明细中应出现：

```text
input_alignment_source = gt_aligner
user_end_source        = gt_aligner
```

## ASR / LLM judge

- ASR + ForcedAligner：`common/asr_qwen3.py`，配置在 `config/*.yaml` 的 `asr` 段。
- LLM judge：提示词在 `common/turn_judge_prompts.py`，配置在 `config/*.yaml` 的 `judge` 段。
- 不需要 LLM 时用 `--llm-mode off`。

## 注意事项

- `smart_turn_v2` 是 config 级差异，不需要第二套推理代码。
- 服务端可能在 `session.updated` 中回显 `silence_duration_ms`；以实际回显为准。
- 不要把 `config/credentials.txt`、`results/`、`datasets/data/` 提交到 git。
