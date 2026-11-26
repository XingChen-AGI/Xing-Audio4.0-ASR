# Alibaba-Qwen-Audio-3.1-ASR-Flash-Message-api · 通用电话能力

阿里云百炼实时识别（WebSocket），模型 `qwen-audio-3.1-asr-flash-message`，按 100ms 分片实时发送；每把 Key 开 `--streams-per-key` 路并发。每条结果另存 `<output-dir>/items/<uttid>.json`。

密钥为配置文件传入、输入支持 wav.list / wav.scp / 单个音频、输出可选 text / json。

## 目录

| 文件 | 说明 |
|---|---|
| `aliyun_qwen_message_asr.py` | 调用脚本（依赖同目录 `aliyun_qwen_asr.py`） |
| `aliyun_qwen_asr.py` | Message 脚本依赖的公共代码（凭据池、结果文件等） |
| `asr_io.py` | 输入/输出公共模块：wav.list / wav.scp / 单个音频；text / json 输出 |
| `config.json` | **接口配置**（`YOUR_` 占位符换成自己的密钥） |
| `run.sh` | 一键运行：识别（stage 0）+ CER（stage 1），本场景参数已写好 |
| `requirements.txt` | 依赖 |

## 通用电话能力的处理

接口只收 16k：有 ffmpeg 用 ffmpeg 重采样，没有则用 scipy 重采样（不改原文件）。不加 `--keep-dialect`。

## 配置 `config.json`

```json
{
  "accounts": [
    {
      "name": "account_1",
      "base_url": "https://YOUR_WORKSPACE_ID.cn-beijing.maas.aliyuncs.com/api/v1",
      "api_keys": [
        "YOUR_DASHSCOPE_API_KEY"
      ]
    }
  ]
}
```

| 字段 | 说明 |
|---|---|
| `accounts` | 可配多个账号/多把 Key；base_url 必须是开通了 Message 模型的业务空间地址（`YOUR_WORKSPACE_ID` 换成自己的业务空间，如 ws-xxxx） |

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
python aliyun_qwen_message_asr.py --config config.json --streams-per-key 8 [--keep-dialect] --input wav.scp --output-dir work --output hyp.txt --format text
```

## CER 计算

`../computer_wer.py`（上一级目录，各模型共用）先对参考和识别文本做文本规范化（繁转简、数字/单位/年份读法统一、去标点等，规则见 `../README_TN.md`），再按汉字逐字、英文按词对齐，`errs-hyp.txt` 第一行的 `%WER` 对中文即逐字 CER。缺失的识别结果按整句删除计入。
