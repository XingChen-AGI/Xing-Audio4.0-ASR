# MAI-Transcribe 2 / OpenRouter

`infer_mai_2_transcribe.py` 调用同步 `/audio/transcriptions` 接口，模型默认
`microsoft/mai-transcribe-2`。默认开启 diarization，使用 verbose_json word 时间戳，
按已有 `merge_words` 规则合并，保留零时间戳与零时长 word。
服务端返回的 word 时间超过 cut 末尾时，截断到 cut 实际时长并记录 warning；
完全位于末尾之后的 word 保留文本，截为末尾的零时长 word。
`--recover-raw` 和 `--resume` 在复用已保存的响应时沿用这一处理方式。
`--poll-interval` 不参与此同步流程；使用 `--request-timeout`、`--task-timeout` 控制等待。
`--concurrency` 限制同时处理的 cut 数。MAI 按任务完成顺序保存结果并补充新任务，
不等待较早的慢请求；输出行顺序可能与输入不同，请按 cut ID 对应。
`--upload-concurrency` 单独限制编码/OSS 上传阶段，`--submit-rpm` 限制提交频率。
运行日志分别报告编码完成、开始提交、收到响应、结果保存。
`raw.jsonl` 在收到响应时写入，`saved` 则表示解析后的结果已写入输出。

## 本地压缩上传（默认 FLAC）

```bash
export OPENROUTER_API_KEY='你的 key'
python mai-2-transcribe/infer_mai_2_transcribe.py \
  --cuts /path/to/cuts.jsonl.gz --output results/mai/hyp.jsonl.gz
```

- `--audio-format flac`：默认，PCM16 FLAC，相对于已有 PCM16 WAV 无损压缩。
- `--audio-format mp3`：自动选择满足文件大小预算的最高合法 CBR 码率；需要 PATH 中有支持 libmp3lame 的 ffmpeg。
- `--mp3-max-mb 24`：MP3 文件预算，默认 24 MB（十进制），为 25 MB 上传限制留余量；同时受 `--max-upload-mb` 约束。根据实际样本数/采样率预估，编码后复查大小，超限逐档降码率重新编码；最低码率仍超限则报错。
- `--mp3-bitrate 64`：可选的码率上限（kbps），设置后只在不超过 64 kbps 的档位中选择，不再表示强制固定码率。实际码率和文件大小写入运行日志。
- 例如 2362.945 秒的 16 kHz 音频，默认预算下预计选择 80 kbps，文件约 23.63 MB，base64 约 31.51 MB；实际以编码结果为准。
- `--audio-format wav`：PCM16 WAV。
- 编码的是每个 cut 的实际音频，沿用 `--mono-mode first|mixdown`，不自动分块。
- `--max-upload-mb` 默认 512 MiB，检查**编码后的文件**。内联请求还会检查包含 base64 的完整 JSON 是否超过实测网关上限 50 MiB。下游仍可能有更小限制。

## 上传阿里云 OSS 后使用 URL

```bash
export OSS_ACCESS_KEY_ID='你的 access key id'
export OSS_ACCESS_KEY_SECRET='你的 access key secret'
export OSS_ENDPOINT='https://oss-cn-hangzhou.aliyuncs.com'
export OSS_BUCKET_NAME='你的 bucket'
# 使用 STS 时另外设置 OSS_SECURITY_TOKEN
python mai-2-transcribe/infer_mai_2_transcribe.py \
  --cuts /path/to/cuts.jsonl.gz --output results/mai/hyp.jsonl.gz \
  --oss-upload --audio-format flac
```

需要 `oss2`。endpoint/bucket 也支持 `--oss-endpoint`、`--oss-bucket`。
使用公网 HTTPS endpoint，默认对象前缀 `mai-transcribe-2`，可用 `--oss-prefix` 修改。
每次上传使用唯一对象名、private ACL，并生成签名 GET URL，通过
`input_audio: {"url": "https://..."}` 提交 OpenRouter，不再内联 base64。
`--oss-url-expiry` 默认 86400 秒，必须大于 task-timeout 与 request-timeout 之和。
签名 URL 不写入请求日志。上传对象不会自动删除，请按需配置 OSS 生命周期规则。
URL 过期不代表对象已删除。

## 使用已有 URL

```bash
# audio_urls.scp: 每行 <cut-id> <可由服务端访问的 HTTP(S) 音频 URL>
python mai-2-transcribe/infer_mai_2_transcribe.py \
  --cuts /path/to/cuts.jsonl.gz --url-scp audio_urls.scp \
  --output results/mai/hyp.jsonl.gz
```

URL 对应音频必须与 cut 的内容和时长完全一致。此模式跳过本地编码与 OSS 上传，
不使用 `--audio-format`/`--mp3-bitrate`。`--oss-upload`、`--url-scp`、`--upload` 互斥。

[OpenRouter API](https://openrouter.ai/docs/api/api-reference/stt/create-transcription)
支持 URL 输入，但 MAI/Azure 通道能否实际接受仍需实测；不支持时直接报告服务端错误，
不自动重新上传或重复计费请求。URL 方式绕过内联请求体大小限制，不解除模型时长、
下载超时和长音频 diarization 限制。

## 其他选项

Kaldi 输入使用 `--wav-scp`，STM 输出使用 `.stm` 后缀。
支持 `--resume`、`--recover-raw`、`--rttm`；默认保存 `raw.jsonl` 和 `logging.jsonl`。
恢复已有 raw 不需要密钥、OSS 或 ffmpeg，也不会发出请求。
`--no-diarization` 关闭说话人区分；开启时缺少 word speaker 会报错。
`--language-code zh` 指定语言；`--keyterms example-term` 提供词表提示。
`--transcribe-style verbatim` 适合逐字评测，`clean` 适合整理后的可读文本。
