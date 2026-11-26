# StepAudio-3-Realtime

阶跃星辰 StepAudio-3-Realtime 的 turn-taking 评测入口。

StepAudio 使用 `server_vad`；与 Qwen 的 `smart_turn` 不是同一种判停机制。

## 目录

```text
stepaudio-3-realtime/
├── README.md
├── run.sh
├── common -> ../qwen-audio-3.1-realtime-plus/common
├── config -> ../qwen-audio-3.1-realtime-plus/config
├── datasets -> ../qwen-audio-3.1-realtime-plus/datasets
├── docs -> ../qwen-audio-3.1-realtime-plus/docs
├── requirements.txt -> ../qwen-audio-3.1-realtime-plus/requirements.txt
└── scripts/
    └── infer_stepaudio3_realtime.py
```

共享代码、配置、数据目录都通过相对软连接指向 `qwen-audio-3.1-realtime-plus/`。

## 准备 API Key

```bash
export STEP_API_KEY=YOUR_STEP_API_KEY
```

## 运行

```bash
./run.sh infer --dataset ez_zh --task complete
./run.sh infer --dataset ez_zh --task complete --limit 2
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
results/stepaudio3/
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
./run.sh eval
```

默认输出：

```text
results/eval_turn/
```

可选：

```bash
./run.sh eval --llm-mode ambiguous
./run.sh eval --llm-mode all --llm-workers 8
./run.sh eval --run-asr
```

语义口径：

```bash
./run.sh semantic --llm-mode all --llm-workers 8
```

默认输出 `results/eval_turn_semantic/`；提示词和 GT 对齐脚本与 Qwen 入口共用。

三组批量对比脚本通过软链接提供：

```bash
bash run_all_comparisons.sh
```

实际执行的是 `../qwen-audio-3.1-realtime-plus/run_all_comparisons.sh`。

## 注意事项

- StepAudio 的 `server_vad` 会在服务端判停后自动 commit + response。
- 与 Qwen 的 `smart_turn_v2` 结果不要直接按同一判停机制解释。
- 不要把 `results/`、`datasets/data/`、音频或转写提交到 git。
