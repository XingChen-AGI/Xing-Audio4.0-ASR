# ByteDance-Doubao-SeedASR-2.0-Standard-api · 通用电话能力

豆包语音 SeedASR 2.0 **录音文件识别标准版**（submit 提交 + query 轮询），音频 Base64 上传，`enable_itn=false`，多进程并发（`--num_workers`，默认 8）。

密钥为配置文件传入、输入支持 wav.list / wav.scp / 单个音频、输出可选 text / json。

## 目录

| 文件 | 说明 |
|---|---|
| `seedasr_standard.py` | 调用脚本 |
| `asr_io.py` | 输入/输出公共模块：wav.list / wav.scp / 单个音频；text / json 输出 |
| `config.json` | **接口配置**（`YOUR_` 占位符换成自己的密钥） |
| `run.sh` | 一键运行：识别（stage 0）+ CER（stage 1），本场景参数已写好 |
| `requirements.txt` | 依赖 |

## 通用电话能力的处理

按 WAV 头采样率上报（8k 直接送，不重采样）。

## 配置 `config.json`

```json
{
  "appid": "YOUR_API_KEY",
  "token": "YOUR_ACCESS_TOKEN",
  "resource_id": "volc.seedasr.auc"
}
```

| 字段 | 说明 |
|---|---|
| `appid` | 新版控制台填 API Key；旧版控制台填 App ID |
| `token` | 新版控制台保持占位符或留空；旧版控制台填 Access Token |
| `resource_id` | volc.seedasr.auc = SeedASR 2.0 标准版 |

`YOUR_` 开头的值是占位符，换成自己的密钥；没换时脚本会提示未填写。填好密钥后不要把 `config.json` 提交到代码仓库或发给无关人员。

## 输入与输出

- 输入 `--input`：`wav.list`（每行一个音频路径，uttid 取文件名）、`wav.scp`（每行 `uttid 路径`）、或单个音频路径；列表中的相对路径按列表所在目录解析。
- 输出：`--output` 指定的结果文件，`--format text|json`。text 每行 `uttid 识别结果`；json 每行一个 JSON 对象 `{"uttid", "wav", "text"}`（JSON Lines）。
- 断点续跑：结果文件里已有的 uttid 再次运行时跳过。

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
python seedasr_standard.py --config config.json --input wav.scp --output hyp.txt --format text --num_workers 8
```

## CER 计算

`../computer_wer.py`（上一级目录，各模型共用）先对参考和识别文本做文本规范化（繁转简、数字/单位/年份读法统一、去标点等，规则见 `../README_TN.md`），再按汉字逐字、英文按词对齐，`errs-hyp.txt` 第一行的 `%WER` 对中文即逐字 CER。缺失的识别结果按整句删除计入。
