# 通用电话能力：各家 ASR 测试方法

面向电话场景（主要是 8kHz 音频）。每个子目录对应一个模型，统一了三点：

- **配置文件**：密钥写在 `config.json`，脚本以 `--config config.json` 加载（`YOUR_` 开头的占位符换成自己的密钥）
- **输入** `--input`：`wav.list`（每行一个音频路径，uttid 取文件名）、`wav.scp`（每行 `uttid 路径`）、或单个音频路径
- **输出** `--format text|json`：text 每行 `uttid 识别结果`；json 每行一个 JSON 对象 `{"uttid", "wav", "text"}`；已有结果的 uttid 断点续跑时跳过

每个模型目录只放：调用脚本（`.py`）、`run.sh`（分 stage：本地模型 stage -1 下载模型，stage 0 解码，stage 1 计算 CER；本地模型用 `GPUS=0,1,2,3` 多卡并行）、`config.json`（离线模型填模型路径和解码参数）、`requirements.txt`、`README.md`。CER 计算脚本 `computer_wer.py` 和规则说明 `README_TN.md` 放在本目录，各模型共用。

8k 的处理原则：**不改原始音频**。接口支持 8k 的按 WAV 头采样率上报；只收 16k 的在内存中重采样到 16k。

| 模型 | 接口 / 模型 | 8k 处理 |
|---|---|---|
| [ByteDance-Doubao-SeedASR-2.0-Standard-api](ByteDance-Doubao-SeedASR-2.0-Standard-api/) | 豆包 SeedASR 2.0 录音文件识别标准版 | 原样上报 8k |
| [Alibaba-Qwen-Audio-3.1-ASR-Flash-api](Alibaba-Qwen-Audio-3.1-ASR-Flash-api/) | 阿里云百炼 `qwen-audio-3.1-asr-flash`（HTTP） | 原样上报 8k |
| [Alibaba-Qwen-Audio-3.1-ASR-Flash-Message-api](Alibaba-Qwen-Audio-3.1-ASR-Flash-Message-api/) | 阿里云百炼 `qwen-audio-3.1-asr-flash-message`（WebSocket） | 重采样到 16k（ffmpeg，无则 scipy） |
| [Tencent-Hy-ASR-3.0-preview-api](Tencent-Hy-ASR-3.0-preview-api/) | 腾讯云实时语音识别 WebSocket V2，引擎 Hy-ASR-3.0-preview | 重采样到 16k |
| [TeleAI_XingChenASR3.3](TeleAI_XingChenASR3.3/) | TeleAI 星辰 ASR `XingChenASR3.3`（OpenAI 兼容 `/v1/audio/transcriptions`） | 原样上传 8k |
| [FiredASR2S-AED](FiredASR2S-AED/) | FireRedASR2-AED（本地，batch 96） | 内存中重采样到 16k |
| [FiredASR2S-LLM](FiredASR2S-LLM/) | FireRedASR2-LLM（本地，**batch 1**） | 内存中重采样到 16k |
| [Qwen3-ASR-1.7B](Qwen3-ASR-1.7B/) | Qwen3-ASR-1.7B（本地，qwen-asr） | 原样送入（qwen-asr 内部重采样） |

Qwen Message 在本场景不开 `--keep-dialect`（方言用字会被转写成普通话，如粤语"系啊"→"是啊"）；Qwen Flash 的脚本固定保留方言用字。

## 用法

```bash
cd ByteDance-Doubao-SeedASR-2.0-Standard-api
pip install -r requirements.txt
# 在 config.json 填写密钥
bash run.sh /path/to/test_set/wav.scp /path/to/test_set/text ./results   # 测试集 + CER
```

各目录直接调用脚本的命令、`config.json` 字段说明见子目录 README。打分规则见 [README_TN.md](README_TN.md)。
