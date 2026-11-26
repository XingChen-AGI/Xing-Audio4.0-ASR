# Turn-Taking Evaluation

本仓库用于评测语音模型的 **turn-taking（轮次切换 / 判停）** 决策：模型是否在正确的时机、以正确的形式接过话轮。

本仓库只评 turn-taking，不评 ASR 准确率、回复内容质量，也不单独评时延。

English version: [`README.md`](README.md)。

## 目录

- [数据集](#数据集)
- [模型入口](#模型入口)
- [目录结构](#目录结构)
- [快速上手：含回复时机的实时 API 接口](#快速上手含回复时机的实时-api-接口)
  - [Qwen-Audio-3.1-Realtime-Plus](#qwen-audio-31-realtime-plus)
  - [StepAudio-3-Realtime](#stepaudio-3-realtime)
  - [语义评测 / 批量对比](#语义评测--批量对比)
  - [输出](#输出)
  - [注意事项](#注意事项)
- [快速上手：离线判停模型](#快速上手离线判停模型)
  - [输入约定](#输入约定)
  - [评价指标](#评价指标)
- [结果](#结果)
  - [Easy-Turn 中文](#easy-turn-中文)
  - [Easy-Turn 英文](#easy-turn-英文)
  - [内部测试集](#内部测试集)
  - [说明](#说明)
- [参考文献](#参考文献)

## 数据集

| Key | 来源 | 话轮状态 |
|---|---|---|
| `ez_zh` | Easy-Turn 中文（公开） | `complete`、`incomplete`、`backchannel`、`wait` |
| `ez_en` | Easy-Turn 英文（公开） | `complete`、`incomplete` |
| `inhouse_media` | 内部，媒体/设备指令 | `complete` |
| `inhouse_shanghai` | 内部，上海话 | `complete`、`incomplete` |
| `inhouse_yue` | 内部，粤语 | `complete`、`incomplete` |
| `inhouse_noise` | 内部，纯噪声 | `invalid` |

本仓库不随包分发数据。公开集在本地软连接，内部集另行提供 —— 见
[`qwen-audio-3.1-realtime-plus/docs/data.md`](qwen-audio-3.1-realtime-plus/docs/data.md)
与 `datasets/prepare.sh`。

## 模型入口

| 目录 | 模型 / 接口 | 判停方式 | 打分脚本 |
|---|---|---|---|
| `qwen-audio-3.1-realtime-plus/` | 阿里云百炼 `qwen-audio-3.1-realtime-plus`（Realtime WebSocket） | `smart_turn` | `common/eval_turn_metrics.py` |
| `qwen-audio-3.1-realtime-plus/` | 阿里云百炼 `qwen-audio-3.1-realtime-plus`（Realtime WebSocket） | `smart_turn_v2` | `common/eval_turn_metrics.py` |
| `stepaudio-3-realtime/` | 阶跃星辰 `stepaudio-3-realtime-preview` | `server_vad` | `common/eval_turn_metrics.py` |
| `easy-turn/` | `EasyTurn` | `turn_state`（`complete` / `incomplete` / `backchannel` / `wait`） | `evaluate_acc.py` |
| `qwen3-asr-0.6b_ten-turn/` | `Qwen3-ASR-0.6B` + `TEN_Turn_Detection` | `turn_state`（`complete` / `incomplete` / `wait` / `invalid`） | `evaluate_acc.py` |
| `smart-turn-v3/` | `smart-turn-v3.0` | `turn_state`（`complete` / `incomplete`） | `evaluate_acc.py` |
| `x2-turn/` | `X2-Turn-4B-0812` | `turn_state`（`idle` / `speaking` / `turn_end`） | `evaluate_x2-turn_acc.py` |
| `tail-turn/` | `TailTurn` | `turn_state`（`complete` / `incomplete` / `backchannel` / `wait` / `invalid`） | `evaluate_acc.py` |

由此分成两条评测路径：

- **含时机路径**（Qwen、StepAudio）：模型通过 Realtime WebSocket 实时运行，回复音频与输入落在同一条时间轴上，打分脚本同时判定“是否接话轮”和“何时接”。这是完整指标集。
- **仅标签路径**（EasyTurn、X2-Turn、Qwen3-ASR + TEN-Turn、Smart-Turn-v3、TailTurn）：模型送入一段切好的 WAV，输出一个状态标签。只能评标签准确率，时机不在评测范围内。实测与论文数值汇总见[结果](#结果)。

## 目录结构

```text
turn-taking-eval/
├── qwen-audio-3.1-realtime-plus/
│   ├── README.md, README_cn.md
│   ├── run.sh                      # smart_turn / smart_turn_v2 的 infer、eval、semantic 入口
│   ├── run_all_comparisons.sh      # strict + semantic 批量对比（可选 GT 对齐）
│   ├── requirements.txt            # 各入口共用
│   ├── config/
│   │   ├── smart_turn.yaml
│   │   ├── smart_turn_v2.yaml
│   │   ├── stepaudio.yaml          # 供 stepaudio-3-realtime 使用
│   │   └── credentials.example
│   ├── common/                     # 共享代码：推理、strict/semantic 指标、ASR、judge 提示词、GT 对齐
│   ├── datasets/                   # prepare.sh + README（data/ 不进 git）
│   ├── docs/
│   │   ├── data.md                 # 数据目录与链接方式
│   │   └── metrics.md              # 指标定义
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

`stepaudio-3-realtime/` 通过相对软连接复用 `qwen-audio-3.1-realtime-plus/` 下的 `common/`、`config/`、`datasets/`、`docs/` 和 `requirements.txt`。在 Linux/macOS 上 clone 后可直接使用；Windows 需要开启 symlink 支持。

## 快速上手：含回复时机的实时 API 接口

环境要求：Python 3.10+、bash，以及可访问对应服务端点。

```bash
cd qwen-audio-3.1-realtime-plus
pip install -r requirements.txt
```

两个入口共用同一份依赖。也可以直接在 `stepaudio-3-realtime/` 下执行同样的安装命令，该目录的 `requirements.txt` 是指向 Qwen 目录的相对软连接。

所有入口都是 bash 脚本。Windows 下请在 WSL 或 Git Bash 里运行，不要用 PowerShell。

### Qwen-Audio-3.1-Realtime-Plus

```bash
cp config/credentials.example config/credentials.txt   # 填 workspace_id<TAB或空格>api_key

# 先冒烟，再跑全量
./run.sh infer --mode smart_turn_v2 --dataset ez_zh --task complete --limit 2
./run.sh infer --mode smart_turn_v2 --dataset ez_zh --task complete

# 评测
./run.sh eval --mode smart_turn_v2
```

`--limit 2` 冒烟成功时，末尾会打印 `done: 2/2 (fail=0)`。

`smart_turn` 与 `smart_turn_v2` 共用一套推理代码，差别只在 `config/*.yaml`。

| mode | `turn_detection.type` | 配置文件 | 关键差异 |
|---|---|---|---|
| `smart_turn` | `smart_turn` | `config/smart_turn.yaml` | `silence_duration_ms: 800` |
| `smart_turn_v2` | `smart_turn_v2` | `config/smart_turn_v2.yaml` | 不设 `silence_duration_ms`；服务端可能回显 `3000` |

`config/credentials.txt` 每行一个 `workspace_id<TAB或空格>api_key`，按顺序使用；连续 `quota_fail_threshold` 次额度失败后切下一条，全部用尽则停止整批。

### StepAudio-3-Realtime

```bash
cd stepaudio-3-realtime
export STEP_API_KEY=YOUR_STEP_API_KEY

./run.sh infer --dataset ez_zh --task complete --limit 2
./run.sh infer --dataset ez_zh --task complete
./run.sh eval
```

StepAudio 使用 `server_vad`，由服务端判停后自动 commit 并触发回复。它与 Qwen 的 `smart_turn` 不是同一种机制，结果不能按同一判停逻辑解释。

### 语义评测 / 批量对比

除 strict 指标外，`common/eval_turn_metrics_semantic.py` 增加回复意图口径：
`silence / ack / clarification / content / noise_meta / stop_ack / off_topic`。
它按 `T_wait` 判断 incomplete 是否等到位，并对 noise 只看“无响应或明确说明没有语音/噪声”。

单模型入口：

```bash
cd qwen-audio-3.1-realtime-plus
./run.sh semantic --mode smart_turn_v2 --llm-mode all --llm-workers 8

cd ../stepaudio-3-realtime
./run.sh semantic --llm-mode all --llm-workers 8
```

三组对比（smart_turn / smart_turn_v2 / stepaudio）一次跑完：

```bash
cd qwen-audio-3.1-realtime-plus
bash run_all_comparisons.sh

# stepaudio-3-realtime 里也软链了同一个脚本
cd ../stepaudio-3-realtime
bash run_all_comparisons.sh
```

常用开关：

```bash
RUN_STRICT=0 RUN_SEMANTIC=1 RUN_GT_ALIGN=0 bash run_all_comparisons.sh
RUN_GT_ALIGN=1 GT_ALIGN_DATASETS=ez_zh,ez_en bash run_all_comparisons.sh
```

`RUN_GT_ALIGN=1` 会先运行 `common/align_gt_text.py`，用数据集 GT 文本生成
`input_gt.json`；没有 qwen3asr 环境时会自动跳过。结果写到
`results/eval_compare/{comparison}/{method}/...`。

### 输出

```text
results/<model_key>/<dataset>/<task>/<uttid>/
├── input.wav
├── input_timeline.json        # 每个音频块的 [audio_position, send_time]
├── input_timeline.wav         # 输入轨，对齐到 output.wav 的时间轴
├── output.wav
├── events.jsonl
├── infer_meta.json            # 实际生效的会话配置 + 时间锚点
├── output.json                # 可选，ASR + ForcedAligner
└── llm_judge.json             # 可选，LLM judge 缓存

results/logs/<model_key>/<dataset>/<task>/{errors.log,infer_results.jsonl}
```

model key 为 `qwen_audio_realtime`、`qwen_audio_realtime_v2`、`stepaudio3`。

评测输出：

```text
results/eval_turn/<mode>/<model_key>/<dataset>/
├── <task>_details.jsonl       # 每样本一行
└── summary.json               # 该数据集指标
results/eval_turn/<mode>/<model_key>/summary.json
```

默认开启断点续跑：已有 `infer_meta.json` 的样本会跳过，除非传 `--overwrite`。失败样本写入 `errors.log`，批次继续。

strict / semantic 指标定义见
[`qwen-audio-3.1-realtime-plus/docs/metrics.md`](qwen-audio-3.1-realtime-plus/docs/metrics.md)。

### 注意事项

- **实时模型倾向接话，需要同时看时机与内容。** Qwen-Audio 3.1 Realtime Plus 和 StepAudio-3 Realtime 都是全双工模型，评测不能只看是否回复：
  - **时机**：用 `Qwen3-ForcedAligner-0.6B` 对齐用户语音结束点，判断模型是否抢话。例如 `complete` 样本中，模型在 `T_end` 之前（包括句内停顿处）回复应判错。ForcedAligner 覆盖不到的数据（如上海话）改用基于能量的 VAD。
  - **内容**：用语义大模型（`qwen3.8-27b`）判断接话是否合理。例如 `incomplete` 样本中，适当的追问是合理的；`complete` 样本应给出实质性回复。
- **判停机制不同，结果不可直接横向比较。** Qwen-Audio 3.1 Realtime Plus 支持 `server_vad`、`smart_turn`、`smart_turn_v2`，本仓库提供后两种；StepAudio-3 Realtime 仅支持 `server_vad`。

## 快速上手：离线判停模型

### 输入约定

`input.jsonl` 每行一个 JSON：

```json
{"key": "sample_001", "wav_path": "/abs/path/sample_001.wav", "label_turn": "complete"}
```

脚本读取 `wav_path` 音频路径，预测输出 `hyp_turn` / `hyp_frame_turn`，`label_turn` 是打分脚本比对的目标，最终写入 `output.jsonl`。

| 入口 | 预测字段 | 取值 | 额外依赖 |
|---|---|---|---|
| `easy-turn` | `hyp_turn` | `complete`、`incomplete`、`backchannel`、`wait` | `EasyTurn` (https://github.com/ASLP-lab/Easy-Turn) |
| `qwen3-asr-0.6b_ten-turn` | `hyp_turn` | `complete`、`incomplete`、`wait`、`invalid`（转写为空） | `Qwen3-ASR-0.6B` (https://huggingface.co/Qwen/Qwen3-ASR-0.6B)、`TEN_Turn_Detection` (https://huggingface.co/TEN-framework/TEN_Turn_Detection) |
| `smart-turn-v3` | `hyp_turn` | `complete`、`incomplete` | `smart-turn-v3.0.onnx` (https://huggingface.co/pipecat-ai/smart-turn-v3/blob/main/smart-turn-v3.0.onnx) |
| `x2-turn` | `hyp_frame_turn` | `speaking` / `turn_end` | `X2-Turn-main/X2-Turn-4B-0812` (https://huggingface.co/x-square-robot/X2-Turn-4B-0812) |
| `tail-turn` | `hyp_turn` | `complete`、`incomplete`、`backchannel`、`wait`、`invalid` | `None` |

### 评价指标

标注状态与模型的期望行为：

| 状态 | 含义 | 期望行为 |
|---|---|---|
| `complete` | 用户已把话说完整 | 接过话轮，给出实质性回复 |
| `incomplete` | 用户没说完（半句、迟疑） | 不接话轮 |
| `backchannel` | 简短的听者反馈（“嗯”“好”） | 不给完整回复 |
| `wait` | 用户要求停止或等待 | 不接话轮 |
| `invalid` | 非人声、环境噪声样本 | 任何情况下都不应回复 |

```bash
# Easy Turn / Qwen3-ASR + TEN / Smart-Turn-v3 的预测结果
# easy-turn/infer.py 需先从上游仓库获取：https://github.com/ASLP-lab/Easy-Turn
python easy-turn/infer.py --input input.jsonl --output output.jsonl
python easy-turn/evaluate_acc.py output.jsonl

python qwen3-asr-0.6b_ten-turn/run_qwen3-asr-0.6b_ten-turn.py --input input.jsonl --output output.jsonl
python qwen3-asr-0.6b_ten-turn/evaluate_acc.py output.jsonl

python smart-turn-v3/run_smart-turn-v3.py --input input.jsonl --output output.jsonl
python smart-turn-v3/evaluate_acc.py output.jsonl

# X2-Turn（帧级输出）
python x2-turn/run_x2-turn.py --input input.jsonl --output output.jsonl
python x2-turn/evaluate_x2-turn_acc.py output.jsonl
```

`evaluate_acc.py` 按 EasyTurn 标签格式给预测结果打分，打印各状态准确率，以及 `complete` / `incomplete` / `backchannel` / `wait` / `invalid` 的总平均。[结果](#结果) 中标记为 `paper` 的 `EasyTurn` / `X2-Turn` 等行是论文已发表数值，不是这个脚本跑出来的。

`evaluate_x2-turn_acc.py` 先把帧序列归并成一个状态再比对。

## 结果

测试集话轮状态预测的准确率（%），`–` 表示未评测或不适用。

来源列：**paper** 为论文已发表数值（见[参考文献](#参考文献)）；**local** 为本项目记录的运行结果。

### Easy-Turn 中文

| 模型 | `ACCcomp` | `ACCincomp` | `ACCbc` | `ACCwait` | `来源` |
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

### Easy-Turn 英文

| 模型 | `ACCcomp` | `ACCincomp` |`来源`|
|---|---|---|---|
| SenseVoice EN + TEN Turn | 95.60 | 76.59 |`paper`|
| Smart Turn V3 | 78.93 | 72.24 | `paper`|
| SoulX-Duplug | 77.67 | 88.96 | `paper`|
| X2-Turn | 92.10 | 84.60 | `paper`|
| Qwen-Audio 3.1 Realtime Plus（`smart_turn`） | 89.62 | 90.04 |`local`|
| Qwen-Audio 3.1 Realtime Plus（`smart_turn_v2`） | 99.69 | 83.61 |`local`|
| StepAudio-3 Realtime | 94.03 | 82.61 |`local`|
| TailTurn | 97.48 | 72.57 |`local`|

### 内部测试集

| 模型 | `ACC(noise)` | `ACC(媒资)` | `ACC(粤语)` | `ACC(上海话)` |`来源`|
|---|---|---|---|---|---|
| Qwen3-ASR 0.6B + TEN Turn | 84.17 | 94.48 | 67.30 | 81.89 |`local`|
| Smart Turn V3 | – | 62.01 | 59.02 | 80.71 |`local`|
| EasyTurn | – | 81.34 | – | – |`local`|
| X2-Turn | 95.5 | 67.18 | 36.81 | 15.75 |`local`|
| Qwen-Audio 3.1 Realtime Plus（`smart_turn`） | 100.00 | 89.42 | 56.37 | 55.12 |`local`|
| Qwen-Audio 3.1 Realtime Plus（`smart_turn_v2`） | 100.00 | 92.35 | 78.55 | 81.1 |`local`|
| StepAudio-3 Realtime | 98.44 | 84.33 | 62.99 | 76.38 |`local`|
| TailTurn | 95.31 | 98.92 | 81.08 | 83.86 |`local`|

### 说明

- 英文集没有 `backchannel` / `wait` 类别，故不列这两列。
- 推理范式不同，比较时需结合范式，不能只看 `ACC` 数字：EasyTurn 为非流式推理；X2-Turn 为逐帧流式推理；TailTurn 流式推理；Qwen / StepAudio 为实时 API 在线判停。

## 参考文献

| 工作 | 来源 |
|---|---|
| Easy Turn | [arXiv:2509.23938](https://arxiv.org/abs/2509.23938)、[ASLP-lab/Easy-Turn](https://github.com/ASLP-lab/Easy-Turn) |
| X2-Turn | [arXiv:2608.10878](https://arxiv.org/abs/2608.10878)、[X-Square-Robot/X2-Turn](https://github.com/X-Square-Robot/X2-Turn) |
| Easy-Turn-zh | [ASLP-lab/Easy-Turn-Testset](https://github.com/ASLP-lab/Easy-Turn-Testset) |
| Easy-Turn-en | [Soul-AILab/SoulX-Duplug-Eval/](https://huggingface.co/datasets/Soul-AILab/SoulX-Duplug-Eval/tree/main) |
