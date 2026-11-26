# 归档与推理验证

## 初始归档

- 初始 764 个归档来源文件通过 SHA-256 与大小校验。
- 已删除所有 `results` 下的 128 个 rank 分片 `.jsonl.gz` 及 128 个 `.cuts…` 隐藏文件，共 21,475,898 字节。当时保留 56 个最终 `cuts_hyp.jsonl.gz`，全部 523 个保留的结果文件清理前后 SHA-256 一致。
- 8 份 gzip cuts 全量解压并逐行通过 JSON 解析，共 1765 条 cuts。
- 所有 Python 文件通过语法解析，六个模型的推理 CLI 通过 `--help` 检查。
- 总表共 54 行，六个模型的 AliMeeting 均使用 `zh-norm`。不再用历史 CSV 填补缺失指标。

## 精简推理脚本

把两个模型的 Python 文件单独复制到仓库外临时目录，在该目录运行原项目适用的推理测试，确保无需从原仓库加载本地模块：

- VibeVoice：56 passed，排除 5 个已移除的训练样本推理测试；原 help 测试改为断言不包含 `--ms-swift-jsonl`。
- MOSS：23 passed、19 subtests passed；测试模块的导入改为精简后的顶层 `infer_moss_trans_diar`。
- 验证 cuts/wav 输入、批处理、分块、音频时间轴、原始响应、分布式结果合并及异常输入处理。测试使用模拟模型，没有加载 GPU 权重。

## 统一测评

`scripts/evaluate_meeteval_with_der.py` 与 `MOSS-Transcribe-Diarize-Train/common/evaluate_meeteval_with_der.py` 字节完全一致。

用包含两个说话人的中文小样本作为相同参考与假设，实际运行 `--metrics mdeval wer cpwer tcpwer --normalization mlc-slm --lang zh --metric-workers 1`，四项结果均为 0，并成功生成四个逐条 JSONL 文件。

全部使用 `python`，未安装新依赖，未调用在线 API，未重跑历史模型推理或历史数据集测评。

## 原始响应压缩

43 个 `raw.jsonl` 使用 zstd level 9 压缩，总大小从 1,748,527,681 字节降至 182,059,408 字节，减少 89.59%。逐个解压计算 SHA-256，与压缩前哈希一致后才删除未压缩副本。

## Notsofar1 Plaza 更新

- 七组转写和 35 个评测文件均通过 cut ID 校验，与 129 条 Plaza 参考录音逐条对应。每份评测文件的总分与逐条计数汇总一致。
- 六份 `raw.jsonl.zst` 通过解压校验，内容与选中的源记录一致。
- 重新生成的总表共 55 行，其中 48 行来自其他数据集，内容与更新前一致。
- 使用 Plaza 参考 cuts 和 README 中的评测参数重测 MOSS Pro，五项总分均与归档一致。[重测命令](scripts/README.md#notsofar1-plaza)

## MOSS Pro 补充归档

- 八组新增结果共 74 个文件，均与源文件通过 SHA-256 校验，其中七份 raw 在解压后校验。
- 核验了 946 条转写 cut ID 及 45 个指标文件的逐条计数和总分。InternalSet1 的 19,855 条 STM 转写与 RTTM 的录音 ID 一致。
- 重新生成的总表共 63 行，其中 MOSS Pro 占九行，Notsofar1 使用 129 条 Plaza 录音。
