# 豆包 2.0 录音文件转写

[`infer_doubao_asr_filetrans.py`](infer_doubao_asr_filetrans.py) 使用标准版异步接口，默认资源 ID 为 `volc.seedasr.auc`，默认开启说话人分离及分句时间戳（`enable_speaker_info=true`、`show_utterances=true`）。

## 环境与鉴权

复用 `python`，依赖 `httpx`、`lhotse`，读取本地音频元数据还需对应的音频后端。

```bash
export DOUBAO_API_KEY='你的语音服务 API Key'
```

也可通过 `--api-key` 传入，或填写脚本顶部的 `API_KEY`。旧版控制台使用 `DOUBAO_APP_ID` 和 `DOUBAO_ACCESS_KEY`（或 `--app-id`、`--access-key`）；API Key 优先。

## 输入与运行

支持两种显式输入方式：`--url-scp` 使用服务端可访问的 HTTP(S) 音频 URL；`--upload` 读取本地音频，编码成 PCM16 单声道 WAV 后，以 Base64 字符串写入 `audio.data` 提交到相同的标准版接口。

**验证范围**：截至本次核查，官方标准版任务提交文档仍将 `audio.url` 列为必填，未列出 `audio.data`。因此本地 Base64 路径作为待服务端验证的选项提供，不代表已获官方文档确认。当前只通过模拟 HTTP 测试，未使用真实凭据验证；服务端拒绝时会直接报错，不自动切换接口或重复提交。

`wav.scp` 提供本地音频路径，相对路径以该清单所在目录为基准：

```text
meeting01 /path/to/meeting01.wav
```

本地 Base64 提交无需 URL 清单：

```bash
python doubao-seedasr-2.0/infer_doubao_asr_filetrans.py \
  --wav-scp /path/to/wav.scp --upload \
  --output /path/to/doubao/hyp.stm --raw
```

使用 URL 方式时，`url.scp` 使用相同 ID：

```text
meeting01 https://your-bucket.example.com/meeting01.wav
```

```bash
python doubao-seedasr-2.0/infer_doubao_asr_filetrans.py \
  --wav-scp /path/to/wav.scp \
  --url-scp /path/to/url.scp \
  --output /path/to/doubao/hyp.stm \
  --raw
```

Lhotse 输入改用 `--cuts /path/to/cuts.jsonl.gz`；输出指定 `--output /path/to/doubao/cuts_hyp.jsonl.gz` 即写入带预测 supervisions 的 Lhotse 清单。URL 必须对应**精确的 cut 音频区间和声道**，不能用完整录音 URL 代替其中一个 cut。脚本会校验返回时长与时间戳。

音频格式默认从 URL 路径后缀推断，签名查询参数不影响推断；无扩展名时显式设置 `--audio-format wav`。URL 对应的真实编码必须与指定格式一致。

## 参数与输出

- `--no-diarization`：关闭说话人分离，仍保留分句时间戳。
- `--ssd-version 200`：默认短音频分离配置；长音频非会议场景可增加 `--ssd-mode 1`。
- `--ssd-version 300`：长音频会议场景配置。
- `--language`：默认不传；开启分离时只允许省略或 `zh-CN`。指定其他语言需加 `--no-diarization`。
- `--concurrency`、`--submit-rpm`、`--poll-qps`、`--poll-interval`、`--task-timeout`：控制并发、提交/查询速率及等待时间。
- `--resume`：跳过已保存成功的结果，并从服务日志恢复未完成任务的 task ID，直接继续查询；`--continue-on-error`：记录单条失败并继续；`--overwrite`：覆盖已有输出。

STM 输出为六列：`cut_id channel speaker start end text`，时间单位为秒，数字说话人标签转换为 `S01` 等。`--raw` 将识别响应写入输出目录的 `raw.jsonl`，服务状态写入 `logging.jsonl`（可通过 `--logging` 指定）。HTTP 成功仍会检查 `X-Api-Status-Code`；排队/处理中继续轮询，静音返回空结果，其他业务错误报错。POST 不自动重试；`--get-retries` 对此接口无效。超时或中断不会取消云端任务。

本地上传按 cut 区间和声道读取音频；`--mono-mode first`（默认）选取 cut 的首个声道，`mixdown` 将 cut 的声道混合。`--upload-concurrency`（默认 2）限制同时编码/提交的数量，`--max-upload-mb` 限制编码后的 WAV 大小（Base64 前，MiB），本地模式的 `--audio-format` 仅可省略或设为 `wav`。Base64 使体积增加约三分之一，JSON 序列化还会占用额外内存；这项客户端大小限制不保证服务端接受同样大的 Base64 请求。日志仅记录音频元数据，不写入 Base64 内容。

## 官方文档

- [接入必读](https://docs.volcengine.com/docs/DoubaoVoice/Accessmust-read?lang=zh)
- [标准版任务提交](https://docs.volcengine.com/docs/DoubaoVoice/task-submission-http-1?lang=zh)
- [标准版结果查询](https://docs.volcengine.com/docs/DoubaoVoice/result-query-http-1?lang=zh)
- [说话人分离配置](https://docs.volcengine.com/docs/DoubaoVoice/speaker-separation?lang=zh)

## 中断后恢复云端任务

使用原命令增加 `--resume`，保持相同的 `--output`、`--logging`（默认输出目录下的 `logging.jsonl`）、输入 URL 和识别参数：

```bash
python doubao-seedasr-2.0/infer_doubao_asr_filetrans.py \
  --wav-scp /path/to/wav.scp --url-scp /path/to/url.scp \
  --output /path/to/doubao/hyp.stm --raw --resume --poll-interval 5
```

已提交的任务沿用日志中的 task ID，不再次提交音频。旧版脚本记录的任务也支持恢复；新日志会额外保存服务端返回的 task ID。每次恢复重新计算 `--task-timeout`，查询限流参数可以调整。输入 URL（包括签名参数）、cut 起点/时长和识别配置不一致时会报错，避免误用旧结果。

提交响应丢失时，日志中预先记录的请求 ID 也会用于查询。恢复时先按 cut ID 查找已有 raw：从后往前选择能够解析、时长匹配的结果，直接用于保存输出，不重复追加 raw。新 raw 会附带 `_doubao_task_id` 和 `_doubao_request`，用于核对任务及输入配置；旧 raw 没有任务来源信息，只能依赖 cut ID、已有日志配置及时间戳校验，因此不要跨音频复用 cut ID。

没有可用 raw 时，从新到旧查询日志中同一 cut、相同输入配置的所有任务，重复 task ID 只查询一次。若旧任务返回业务失败（包括 `45000092` task not found），继续尝试其他任务；所有候选都无法复用后，为这条音频创建一个新任务。每条音频每次运行最多重提一次，新任务再失败则报错，避免循环提交。网络超时、HTTP 错误及缺少业务状态码不证明旧任务已经失效，仍报错保留 ID，不自动重提。

`--resume` 即使没有指定 `--raw`，也会检查输出目录下已有的 `raw.jsonl`；自定义位置或压缩 raw 请显式指定 `--raw`。去重在读取和调度时进行，不删除日志历史、不改写已有 raw；已经保存成功的输出仍由公共 resume 逻辑跳过。请保留日志；恢复不取消或延长服务端任务的保留期限。

本地上传恢复时继续使用 `--upload --resume`，无需再次编码或上传音频。恢复校验录音清单、cut 起点/时长、声道、采样率及 `--mono-mode`；不会重新读取音频核验内容，因此不要在原路径下替换音频文件。URL 和本地上传模式不可在同一任务的恢复过程中互换。

零时长 utterance（`start_time == end_time`）保留其文本、说话人和原始时间戳，STM/Lhotse 输出均保留，不再以 nonpositive duration 告警跳过。已有成功输出不会由 `--resume` 自动重新解析。
