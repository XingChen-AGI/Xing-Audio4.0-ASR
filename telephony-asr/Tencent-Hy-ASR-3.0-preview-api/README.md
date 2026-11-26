# Tencent-Hy-ASR-3.0-preview-api · 通用电话能力

腾讯云实时语音识别 WebSocket V2，引擎 `Hy-ASR-3.0-preview`（混元：中英 + 20 种方言，只收 16k、单条 ≤60 秒），200ms 分片 1:1 实时发送，默认 20 路并发（`--concurrency`）。

密钥为配置文件传入、输入支持 wav.list / wav.scp / 单个音频、输出可选 text / json。

## 目录

| 文件 | 说明 |
|---|---|
| `tencent_cloud_asr.py` | 调用脚本 |
| `asr_io.py` | 输入/输出公共模块：wav.list / wav.scp / 单个音频；text / json 输出 |
| `config.json` | **接口配置**（`YOUR_` 占位符换成自己的密钥） |
| `run.sh` | 一键运行：识别（stage 0）+ CER（stage 1），本场景参数已写好 |
| `requirements.txt` | 依赖 |

## 音频要求

- WAV（单声道、16-bit PCM），采样率 8000 或 16000 Hz；其他格式先转成 WAV。
- Hy-ASR-3.0-preview 只收 16k、单条 ≤60 秒；8k 音频由脚本在内存中重采样到 16k（需要 numpy/scipy），不改原文件。

## 通用电话能力的处理

Hy-ASR 只收 16k：8k 电话音频在内存中重采样到 16k（不改原文件）。要用原生 8k 引擎，`engine` 改为 `8k_zh_large`（腾讯电话大模型，非混元）。

## 配置 `config.json`

```json
{
  "secret_id": "YOUR_SECRET_ID",
  "secret_key": "YOUR_SECRET_KEY",
  "app_id": "",
  "engine": "Hy-ASR-3.0-preview"
}
```

| 字段 | 说明 |
|---|---|
| `secret_id` | 腾讯云 API 密钥 SecretId |
| `secret_key` | SecretKey |
| `app_id` | 可选，留空用密钥自动查询 |
| `engine` | Hy-ASR-3.0-preview（混元）；电话也可换 8k_zh_large（非混元，原生 8k） |

`YOUR_` 开头的值是占位符，换成自己的密钥；没换时脚本会提示未填写。填好密钥后不要把 `config.json` 提交到代码仓库或发给无关人员。

## 输入与输出

- 输入 `--input`：`wav.list`（每行一个音频路径，uttid 取文件名）、`wav.scp`（每行 `uttid 路径`）、或单个音频路径；列表中的相对路径按列表所在目录解析。
- 也可用 `--audio-dir` 直接给音频目录（子目录名作为测试集名），与 `--input` 二选一。
- 输出：`--output` 指定的结果文件，`--format text|json`。text 每行 `uttid 识别结果`；json 每行一个 JSON 对象 `{"uttid", "wav", "text"}`（JSON Lines）。默认 `<output-dir>/hyp.txt` 或 `hyp.jsonl`，只含识别成功的条目（失败的在 CER 中按整句删除计入）。
- 断点续跑：`--output-dir`（默认 `results/`）下每条一个 JSON，成功的再次运行时跳过；`--retry-errors` 重跑失败项，`--force` 全部重跑。`summary.json` 是成功/失败计数。

## 运行

`run.sh` 分 stage 执行：**stage 0** 解码 → **stage 1** 计算 CER。默认两个 stage 都跑，`--stage N --stop_stage M` 指定范围。

```bash
pip install -r requirements.txt
# 先在 config.json 填写密钥
bash run.sh /path/to/test_set/wav.scp /path/to/test_set/text ./results   # 测试集 + CER
bash run.sh --stage 1 /path/to/test_set/wav.scp /path/to/test_set/text ./results   # 只重算 CER
```

直接调用脚本：

```bash
python tencent_cloud_asr.py --config config.json --input wav.scp --output-dir work --output hyp.txt --format text --retry-errors
python tencent_cloud_asr.py --config config.json --audio-dir /path/to/test_set/wav --output-dir work --format json
python tencent_cloud_asr.py --config config.json --input wav.scp --dry-run        # 只检查输入，不调接口
python tencent_cloud_asr.py --config config.json --input wav.scp --resolve-appid-only   # 只验证密钥
```

## CER 计算

`../computer_wer.py`（上一级目录，各模型共用）先对参考和识别文本做文本规范化（繁转简、数字/单位/年份读法统一、去标点等，规则见 `../README_TN.md`），再按汉字逐字、英文按词对齐，`errs-hyp.txt` 第一行的 `%WER` 对中文即逐字 CER。缺失的识别结果按整句删除计入。
