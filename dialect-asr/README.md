# 方言ASR能力：各家 ASR 测试方法

面向方言测试集。每个子目录对应一个模型，统一了三点：

- **配置文件**：密钥写在 `config.json`，脚本以 `--config config.json` 加载（`YOUR_` 开头的占位符换成自己的密钥）
- **输入** `--input`：`wav.list`（每行一个音频路径，uttid 取文件名）、`wav.scp`（每行 `uttid 路径`）、或单个音频路径
- **输出** `--format text|json`：text 每行 `uttid 识别结果`；json 每行一个 JSON 对象 `{"uttid", "wav", "text"}`；已有结果的 uttid 断点续跑时跳过

每个模型目录只放：调用脚本（`.py`）、`run.sh`（分 stage：本地模型 stage -1 下载模型，stage 0 解码，stage 1 计算 CER；本地模型用 `GPUS=0,1,2,3` 多卡并行）、`config.json`（离线模型填模型路径和解码参数）、`requirements.txt`、`README.md`。CER 计算脚本 `computer_wer.py` 和规则说明 `README_TN.md` 放在本目录，各模型共用。

| 模型 | 接口 / 模型 | 方言怎么处理 |
|---|---|---|
| [ByteDance-Doubao-SeedASR-2.0-Standard-api](ByteDance-Doubao-SeedASR-2.0-Standard-api/) | 豆包 SeedASR 2.0 录音文件识别标准版 | 自动识别，无参数 |
| [Alibaba-Qwen-Audio-3.1-ASR-Flash-api](Alibaba-Qwen-Audio-3.1-ASR-Flash-api/) | 阿里云百炼 `qwen-audio-3.1-asr-flash`（HTTP） | 脚本固定 `keep_dialect=true`；`--language-hint ""` 自动识别语种 |
| [Alibaba-Qwen-Audio-3.1-ASR-Flash-Message-api](Alibaba-Qwen-Audio-3.1-ASR-Flash-Message-api/) | 阿里云百炼 `qwen-audio-3.1-asr-flash-message`（WebSocket） | `--keep-dialect` |
| [Tencent-Hy-ASR-3.0-preview-api](Tencent-Hy-ASR-3.0-preview-api/) | 腾讯云实时语音识别 WebSocket V2，引擎 Hy-ASR-3.0-preview | Hy-ASR-3.0-preview 自动识别中英 + 20 种方言 |
| [TeleAI_XingChenASR3.3](TeleAI_XingChenASR3.3/) | TeleAI 星辰 ASR `XingChenASR3.3`（OpenAI 兼容 `/v1/audio/transcriptions`） | 无方言参数，同一调用，方言照原话转写 |
| [FiredASR2S-AED](FiredASR2S-AED/) | FireRedASR2-AED（本地，batch 96） | 自动识别，无参数 |
| [FiredASR2S-LLM](FiredASR2S-LLM/) | FireRedASR2-LLM（本地，**batch 1**） | 自动识别，无参数 |
| [Qwen3-ASR-1.7B](Qwen3-ASR-1.7B/) | Qwen3-ASR-1.7B（本地，qwen-asr） | `language` 为 null 自动识别（粤语输出繁体，TN 后正确） |


**繁简体**：Qwen3-ASR-1.7B 等模型对粤语可能输出繁体（係、嘅），`computer_wer.py` 的 TN 会先把参考和识别结果统一转成简体再计算，不需要改调用参数。
**方言用字**：参考文本是方言原字（如粤语"系"），所以要求模型保留方言用字；Qwen Message 不加 `--keep-dialect` 时会把"系啊"转成"是啊"。

## 用法

```bash
cd Alibaba-Qwen-Audio-3.1-ASR-Flash-api
pip install -r requirements.txt
# 在 config.json 填写密钥
bash run.sh /path/to/test_set/wav.scp /path/to/test_set/text ./results   # 测试集 + CER
```

各目录直接调用脚本的命令、`config.json` 字段说明见子目录 README。打分规则见 [README_TN.md](README_TN.md)。
