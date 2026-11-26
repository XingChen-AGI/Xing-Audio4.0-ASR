# FiredASR2S-AED · 方言ASR能力

小红书开源 FireRedASR2-AED（Attention Encoder-Decoder，模型 4.7GB），本地 GPU 推理，batch_size 96、beam 3，按时长排序后成批解码；输出不带标点。

密钥为配置文件传入、输入支持 wav.list / wav.scp / 单个音频、输出可选 text / json。

## 目录

| 文件 | 说明 |
|---|---|
| `speech2text.py` | 调用脚本（单卡；`--shard i/N` 只处理第 i 片，run.sh 多卡时自动传） |
| `asr_io.py` | 输入/输出公共模块：wav.list / wav.scp / 单个音频；text / json 输出 |
| `config.json` | **模型配置**：模型路径（默认 `pretrained_models/`，stage -1 下载到这里）+ 解码参数（已设好默认值） |
| `run.sh` | 一键运行：下载模型（stage -1）+ 识别（stage 0）+ CER（stage 1）；`GPUS=0,1,2,3` 多卡并行（按卡数切分输入，结束后按输入顺序合并） |
| `requirements.txt` | 依赖 |

## 音频要求

WAV（soundfile 能读的格式均可），任意采样率；模型只收 16k，脚本在内存中重采样到 16k、多声道取平均（不改原文件）。

## 方言ASR能力的处理

模型自动识别普通话与 20+ 种方言/口音，无方言参数。

## 配置 `config.json`

| 字段 | 本场景取值 |
|---|---|
| `asr_type` | `"aed"` |
| `repo` | `"pretrained_models/FireRedASR2S"` |
| `model_dir` | `"pretrained_models/FireRedASR2-AED"` |
| `use_gpu` | `1` |
| `use_half` | `0` |
| `batch_size` | `96` |
| `beam_size` | `3` |
| `nbest` | `1` |
| `decode_max_len` | `300` |
| `softmax_smoothing` | `1.25` |
| `aed_length_penalty` | `0.6` |
| `eos_penalty` | `1.0` |
| `elm_dir` | `""` |
| `elm_weight` | `0.0` |
| `sort_wav_by_dur` | `1` |

路径是相对于 `config.json` 所在目录的本地路径，`bash run.sh --stage -1 --stop_stage -1` 会把模型下载到这里，也可以改成已下载好的目录；`_说明` 字段只是注释，脚本会忽略。

## 输入与输出

- 输入 `--input`：`wav.list`（每行一个音频路径，uttid 取文件名）、`wav.scp`（每行 `uttid 路径`）、或单个音频路径；列表中的相对路径按列表所在目录解析。
- 输出：`--output` 指定的结果文件，`--format text|json`。text 每行 `uttid 识别结果`；json 每行一个 JSON 对象 `{"uttid", "wav", "text"}`（JSON Lines）。
- 断点续跑：结果文件（以及多卡未合并的 `<output>.part*`）里已有的 uttid 再次运行时跳过；读取或识别失败的条目不写入，重跑时自动重试。

## 运行

`run.sh` 分 stage 执行：**stage -1** 下载模型（约 4.7GB；已存在则跳过；先 `git clone` FireRedASR2S 代码仓库，再用 `huggingface_hub` 下载 `FireRedTeam/FireRedASR2-AED`）→ **stage 0** 解码 → **stage 1** 计算 CER。默认从 stage -1 跑到 stage 1，`--stage N --stop_stage M` 指定范围。

```bash
pip install -r requirements.txt
# 模型默认下载到 pretrained_models/（路径在 config.json，可改）
GPUS=0,1,2,3 bash run.sh /path/to/test_set/wav.scp /path/to/test_set/text ./results   # 测试集 + CER，4 卡
bash run.sh --stage -1 --stop_stage -1                                       # 只下载模型
bash run.sh --stage 1 /path/to/test_set/wav.scp /path/to/test_set/text ./results   # 只重算 CER
```

直接调用脚本：

```bash
GPUS=0,1,2,3 bash run.sh wav.scp ref.txt ./results                                        # 多卡（识别 + CER）
python speech2text.py --config config.json --input wav.scp --output hyp.txt --format json                 # 单卡
```

## CER 计算

`../computer_wer.py`（上一级目录，各模型共用）先对参考和识别文本做文本规范化（繁转简、数字/单位/年份读法统一、去标点等，规则见 `../README_TN.md`），再按汉字逐字、英文按词对齐，`errs-hyp.txt` 第一行的 `%WER` 对中文即逐字 CER。缺失的识别结果按整句删除计入。
