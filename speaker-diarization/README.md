# SD-Benchmarks

模型调用、测评及结果归档。

## 文档索引

- [mai-2-transcribe](mai-2-transcribe/README.md)
- [elevenlab-scribe-v2](elevenlab-scribe-v2/README.md)
- [doubao-seedasr-2.0](doubao-seedasr-2.0/README.md)
- [qwen-3.1-asr-flash-filetrans](qwen-3.1-asr-flash-filetrans/README.md)
- [vibevoice-asr-7b](vibevoice-asr-7b/README.md)
- [moss-transcribe-diarize-0.9b](moss-transcribe-diarize-0.9b/README.md)
- [moss-trans-diar-pro](moss-trans-diar-pro/README.md)

- [统一测评脚本及命令](scripts/README.md)
- [归档与推理验证](VALIDATION.md)
- [参考 cuts 索引](data/README.md)
- [完整汇总 CSV](results.csv) / [JSON](results.json)

## 数据来源与许可

多通道语料在本基准中以单通道音频输入模型。[参考 cuts 索引](data/README.md)

| 数据集 | 发行入口 | 本基准的音频 | 发行版许可 |
| --- | --- | --- | --- |
| AISHELL-4 | [AISHELL · OpenSLR SLR111](https://www.openslr.org/111/) | 测试集，单通道输入（参考 cuts 记录全部 8 个声道） | [CC-BY-SA-4.0](LICENSES/CC-BY-SA-4.0.txt) |
| AliMeeting | [阿里巴巴 · OpenSLR SLR119](https://www.openslr.org/119/) | 测试集，远场单通道（SDM） | [CC-BY-SA-4.0](LICENSES/CC-BY-SA-4.0.txt) |
| MagicData-RAMC | [Magic Data · OpenSLR SLR123](https://www.openslr.org/123/) | 测试集，单通道 | [CC-BY-NC-ND-4.0](LICENSES/CC-BY-NC-ND-4.0.txt) |
| AMI Meeting Corpus | [AMI 语料库](https://groups.inf.ed.ac.uk/ami/corpus/) | SDM 测试集，`Array1-01` 单通道 | [CC-BY-4.0](LICENSES/CC-BY-4.0.txt) |
| NOTSOFAR-1 | [Microsoft · Hugging Face](https://huggingface.co/datasets/microsoft/NOTSOFAR) | 评估集 Plaza 子集，129 条，`ch0` 单通道 | [CC-BY-4.0](LICENSES/CC-BY-4.0.txt) |
| MLC-SLM | [Nexdata MLC-SLM](https://www.nexdata.ai/competition/mlc-slm) | 开发集，单通道 | 赛事数据使用协议，见发行页的 Data Access and Usage |
| CallHome | [TalkBank · Hugging Face](https://huggingface.co/datasets/talkbank/callhome) | 5 种语言，660 条单通道录音 | [CC-BY-NC-SA-4.0](LICENSES/CC-BY-NC-SA-4.0.txt) |

标准许可原文按 SPDX 标识符命名并存放在 [LICENSES/](LICENSES/)。[REUSE 许可文件规范](https://reuse.software/spec/#license-files) · [SPDX 许可原文](https://github.com/spdx/license-list-data/tree/main/text)

> 说明：以上数据集文件和参考 cuts **不适用仓库根目录的 Apache-2.0 许可**。代码与数据采用分开的许可边界；数据集文件继续遵循上表及 `LICENSES/` 中的原始许可。

## 商业 API

| 模型 | 官方文档 | 提交地址 |
| --- | --- | --- |
| `mai-2-transcribe`[^mai-openrouter] | [Microsoft AI · MAI-Transcribe-2](https://microsoft.ai/models/mai-transcribe-2/) | `POST https://openrouter.ai/api/v1/audio/transcriptions` |
| `elevenlab-scribe-v2` | [ElevenLabs · Speech to Text](https://elevenlabs.io/docs/api-reference/speech-to-text/convert) | `POST https://api.elevenlabs.io/v1/speech-to-text` |
| `doubao-seedasr-2.0` | [火山引擎 · 录音文件识别标准版](https://docs.volcengine.com/docs/doubao-voice/large-model-recording-file-recognition-standard-version-api?lang=zh) | `POST https://openspeech.bytedance.com/api/v3/auc/bigmodel/submit` |
| `qwen-3.1-asr-flash-filetrans` | [阿里云百炼 · Qwen-Audio-ASR-Filetrans](https://help.aliyun.com/zh/model-studio/qwen-audio-asr-filetrans-http-api) | `POST https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/api/v1/services/audio/asr/transcription`（北京） |
| `moss-trans-diar-pro` | [MOSS API · 音频转写](https://platform.moss.cn/docs/reference/transcriptions/) | `POST https://api.mosi.cn/v1/audio/transcriptions` |

[^mai-openrouter]: 本次 MAI-Transcribe-2 测评通过 OpenRouter 调用，模型 ID 为 `microsoft/mai-transcribe-2`。[OpenRouter 模型页](https://openrouter.ai/microsoft/mai-transcribe-2)

## 目录与复现

评测文件位于各模型的 `results/<数据集>` 目录。通过 `--metrics mdeval wer cpwer tcpwer` 可一次计算四项指标。[统一测评脚本](scripts/evaluate_meeteval_with_der.py)
汇总表优先使用标准数据集目录。Qwen 的 `ami`、`ramc` 分别对应 `ami-sdm-test`、`ramc-test`。各模型 README 提供调用和重测命令。

命令中的 `python` 使用当前环境。测评依赖见 `scripts/requirements-eval.txt`，可通过 `python -m pip install -r SD-Benchmarks/scripts/requirements-eval.txt` 安装。
API 调用另需 httpx、lhotse、numpy、soundfile 等原脚本依赖；MAI 的 MP3 编码需要 ffmpeg。开源模型测试环境：NVIDIA A800、CUDA 12.8、PyTorch 2.11、vLLM 0.26.0。

```bash
# 在本仓库根目录重新生成汇总表
python summarize_results.py
```

## 本地推理产物

转写（`cuts_hyp.jsonl.gz`）和说话人分段（`*.rttm`）保存在本地。

## 结果口径

- Notsofar1 的七组归档均使用 129 条 Plaza 录音。`results/notsofar1-eval` 下的本地转写和 `wer`、`cpwer`、`tcpwer`、`mdeval`、`dscore` 使用相同的 cut ID。[Plaza 参考 cuts](data/cuts_notsofar1-eval_plaza.jsonl.gz)
- VibeVoice 和 MOSS 0.9B 的 Plaza 指标从逐条记录汇总。
- Notsofar1 的 `greedy_orcwer.jsonl` 和 `hallucinated_hyp.jsonl` 来自全量运行。
- AliMeeting 已有 `zh-norm` 的模型以该目录的指标为准。MOSS Pro 的 AliMeeting 和 RAMC 使用数据集目录的主评测。
- MLC-SLM（`mlc-slm-dev`）和 CallHome（`callhome`）汇总 DER 指标。
- 从指标 JSONL 的 overall 行读取结果；无 overall 时按总 errors / 总 length 加权，避免重复计算 overall 或简单平均各录音。
- DER 汇总采用 `mdeval.jsonl`。`dscore.jsonl` 保存使用 dscore 计算的 DER。
- WER/cpWER/tcpWER 对中文通常为字符错误率；不能直接将不同数据集结果混成跨数据集总分。
- 所有总表数值均来自评测指标文件或 DER 日志。
- `—` 表示对应指标未归档。

## 总测试结果

全部数值为百分比；每行来源可追溯，越低越好。

### [mai-2-transcribe](mai-2-transcribe/README.md)

| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| aishell4 | 19.64 | 14.67 | 36.82 | 38.71 | [评测结果](mai-2-transcribe/results/aishell4/) |
| alimeeting | 19.35 | 23.74 | 28.40 | 29.28 | [归一化评测](mai-2-transcribe/results/alimeeting/zh-norm/) |
| ramc-test | 7.29 | 11.51 | 15.00 | 15.81 | [评测结果](mai-2-transcribe/results/ramc-test/) |
| ami-sdm-test | 27.89 | 23.70 | 35.43 | 38.26 | [评测结果](mai-2-transcribe/results/ami-sdm-test/) |
| notsofar1-eval | 20.08 | 24.29 | 29.65 | 30.94 | [Plaza 子集](mai-2-transcribe/results/notsofar1-eval/) |
| mlc-slm-dev | 12.50 | — | — | — | [评测结果](mai-2-transcribe/results/mlc-slm-dev/) |
| callhome | 18.46 | — | — | — | [评测结果](mai-2-transcribe/results/callhome/) |

### [elevenlab-scribe-v2](elevenlab-scribe-v2/README.md)

| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| aishell4 | 18.40 | 15.76 | 32.91 | 35.25 | [评测结果](elevenlab-scribe-v2/results/aishell4/) |
| alimeeting | 22.49 | 25.52 | 33.20 | 34.94 | [归一化评测](elevenlab-scribe-v2/results/alimeeting/zh-norm/) |
| ramc-test | 8.91 | 12.22 | 18.47 | 19.50 | [评测结果](elevenlab-scribe-v2/results/ramc-test/) |
| ami-sdm-test | 28.81 | 22.48 | 35.82 | 37.70 | [评测结果](elevenlab-scribe-v2/results/ami-sdm-test/) |
| notsofar1-eval | 22.41 | 24.28 | 33.63 | 35.09 | [Plaza 子集](elevenlab-scribe-v2/results/notsofar1-eval/) |
| mlc-slm-dev | 36.50 | — | — | — | [评测结果](elevenlab-scribe-v2/results/mlc-slm-dev/) |
| callhome | 33.14 | — | — | — | [评测结果](elevenlab-scribe-v2/results/callhome/) |

### [doubao-seedasr-2.0](doubao-seedasr-2.0/README.md)

| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| aishell4 | 13.35 | 13.58 | 24.37 | 26.85 | [评测结果](doubao-seedasr-2.0/results/aishell4/) |
| alimeeting | 21.90 | 26.67 | 29.37 | 31.03 | [归一化评测](doubao-seedasr-2.0/results/alimeeting/zh-norm/) |
| ramc-test | 17.75 | 10.25 | 27.70 | 29.98 | [评测结果](doubao-seedasr-2.0/results/ramc-test/) |
| ami-sdm-test | 44.51 | 42.77 | 53.11 | 59.26 | [评测结果](doubao-seedasr-2.0/results/ami-sdm-test/) |
| notsofar1-eval | 34.47 | 38.79 | 57.81 | 64.37 | [Plaza 子集](doubao-seedasr-2.0/results/notsofar1-eval/) |
| mlc-slm-dev | 51.39 | — | — | — | [评测结果](doubao-seedasr-2.0/results/mlc-slm-dev/) |
| callhome | 55.86 | — | — | — | [评测结果](doubao-seedasr-2.0/results/callhome/) |

### [qwen-3.1-asr-flash-filetrans](qwen-3.1-asr-flash-filetrans/README.md)

| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| aishell4 | 11.56 | 16.22 | 19.43 | 20.09 | [评测结果](qwen-3.1-asr-flash-filetrans/results/aishell4/) |
| alimeeting | 20.28 | 26.77 | 31.97 | 33.08 | [归一化评测](qwen-3.1-asr-flash-filetrans/results/alimeeting/zh-norm/) |
| ramc-test | 9.00 | 11.04 | 18.03 | 19.27 | [评测结果](qwen-3.1-asr-flash-filetrans/results/ramc/) |
| ami-sdm-test | 26.04 | 31.78 | 36.44 | 37.59 | [评测结果](qwen-3.1-asr-flash-filetrans/results/ami/) |
| notsofar1-eval | 22.42 | 27.74 | 42.72 | 45.01 | [Plaza 子集](qwen-3.1-asr-flash-filetrans/results/notsofar1-eval/) |
| mlc-slm-dev | 14.47 | — | — | — | [评测结果](qwen-3.1-asr-flash-filetrans/results/mlc-slm-dev/) |
| callhome | 25.86 | — | — | — | [评测结果](qwen-3.1-asr-flash-filetrans/results/callhome/) |

### [vibevoice-asr-7b](vibevoice-asr-7b/README.md)

| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| aishell4 | 12.90 | 18.84 | 23.41 | 23.87 | [评测结果](vibevoice-asr-7b/results/aishell4/) |
| alimeeting | 27.50 | 34.04 | 37.39 | 37.60 | [归一化评测](vibevoice-asr-7b/results/alimeeting/zh-norm/) |
| ramc-test | 13.29 | 14.58 | 17.61 | 18.50 | [评测结果](vibevoice-asr-7b/results/ramc-test/) |
| ami-sdm-test | 35.33 | 29.78 | 42.68 | 43.62 | [评测结果](vibevoice-asr-7b/results/ami-sdm-test/) |
| notsofar1-eval | 19.41 | 30.75 | 36.67 | 37.86 | [Plaza 子集](vibevoice-asr-7b/results/notsofar1-eval/) |
| mlc-slm-dev | 14.36 | — | — | — | [评测结果](vibevoice-asr-7b/results/mlc-slm-dev/) |
| callhome | 18.99 | — | — | — | [评测结果](vibevoice-asr-7b/results/callhome/) |

### [moss-transcribe-diarize-0.9b](moss-transcribe-diarize-0.9b/README.md)

| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| aishell4 | 4.09 | 13.97 | 13.59 | 13.87 | [评测结果](moss-transcribe-diarize-0.9b/results/aishell4/) |
| alimeeting | 7.02 | 20.69 | 17.04 | 17.24 | [归一化评测](moss-transcribe-diarize-0.9b/results/alimeeting/zh-norm/) |
| ramc-test | 6.23 | 10.24 | 13.50 | 14.31 | [评测结果](moss-transcribe-diarize-0.9b/results/ramc-test/) |
| ami-sdm-test | 23.34 | 30.06 | 31.70 | 32.64 | [评测结果](moss-transcribe-diarize-0.9b/results/ami-sdm-test/) |
| notsofar1-eval | 13.76 | 25.56 | 27.60 | 28.34 | [Plaza 子集](moss-transcribe-diarize-0.9b/results/notsofar1-eval/) |
| mlc-slm-dev | 9.07 | — | — | — | [评测结果](moss-transcribe-diarize-0.9b/results/mlc-slm-dev/) |
| callhome | 15.97 | — | — | — | [评测结果](moss-transcribe-diarize-0.9b/results/callhome/) |

### [moss-trans-diar-pro](moss-trans-diar-pro/README.md)

| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| aishell4 | 6.57 | 13.71 | 17.86 | 18.30 | [评测结果](moss-trans-diar-pro/results/aishell4/) |
| alimeeting | 5.68 | 19.18 | 15.30 | 15.49 | [评测结果](moss-trans-diar-pro/results/alimeeting/) |
| ramc-test | 17.48 | 20.03 | 21.16 | 21.24 | [评测结果](moss-trans-diar-pro/results/ramc-test/) |
| ami-sdm-test | 13.27 | 21.52 | 21.26 | 22.17 | [评测结果](moss-trans-diar-pro/results/ami-sdm-test/) |
| notsofar1-eval | 16.66 | 25.86 | 27.92 | 28.48 | [Plaza 子集](moss-trans-diar-pro/results/notsofar1-eval/) |
| mlc-slm-dev | 9.83 | — | — | — | [评测结果](moss-trans-diar-pro/results/mlc-slm-dev/) |
| callhome | 18.13 | — | — | — | [评测结果](moss-trans-diar-pro/results/callhome/) |

