# Google STT V2 / Azure Batch / ElevenLabs Scribe V2

新增三个命令入口，沿用 Qwen/MOSS 的 Kaldi/Lhotse 输入与 STM/Lhotse 输出约定：

| 平台 | 脚本 | 本地音频流程 | 已托管音频 |
| --- | --- | --- | --- |
| Google Speech-to-Text V2 | `infer_google_stt_v2.py` | 裁剪 WAV → GCS → BatchRecognize → 轮询 | `--url-scp` 映射 `gs://bucket/object` |
| Azure Batch Transcription | `infer_azure_batch_transcription.py` | 裁剪 WAV → Azure Blob → 提交任务 → 轮询 → 下载 | `--url-scp` 映射 HTTP(S) URL |
| ElevenLabs Scribe V2 | `infer_elevenlabs_scribe_v2.py` | 裁剪 WAV → 内存文件 → 异步 curl multipart 上传 | `--url-scp` 映射 HTTPS URL，通过 `source_url` 提交 |

三个入口复用 `asr_filetrans_common.py`；启用 `--rttm` 时还需要同目录的 `export_cuts_to_rttm.py`。
Qwen、MOSS 和豆包也复用该模块的 raw 恢复/历史 task 辅助逻辑，但各自保留独立客户端。

## Python 环境

使用 `python`，已有 `httpx`、`lhotse`、`numpy`、`soundfile`。
Google 显式 access token 模式、Azure 和 ElevenLabs 不需要额外云厂商 SDK。
Google ADC 自动刷新模式另外需要 `google-auth`，当前环境未安装；使用 ADC 时才按需安装：

```bash
uv pip install \
  --python python 'google-auth[requests]'
```

## Google Speech-to-Text V2

默认模型 `chirp_3`、地域 `us`、`--language-codes auto`，开启说话人分离和词时间戳。
地域也可用 `eu`；其他模型、地域、语言组合以官方支持表为准。
默认地域的 API 地址为 `https://us-speech.googleapis.com/v2`。

配置 Google Cloud 项目和已有 GCS bucket。调用账户需能调用 Speech API，并在本地上传模式下
写入 bucket；Speech 服务代理还需读取输入对象。
Google BatchRecognize 仅接受 GCS 输入，每个 cut 单独提交一个文件，使用内联结果。

```bash
export GOOGLE_CLOUD_PROJECT='your-project-id'
export GOOGLE_STT_GCS_BUCKET='your-existing-bucket'

# 已安装 gcloud 时，可获取短期 OAuth access token。
export GOOGLE_ACCESS_TOKEN="$(gcloud auth print-access-token)"

python /path/to/infer_google_stt_v2.py \
  --cuts /path/to/cuts.jsonl.gz \
  --output /path/to/google/cuts_hyp.jsonl.gz \
  --concurrency 8 --raw
```

Token 优先级为 `--access-token` > `GOOGLE_ACCESS_TOKEN` > 脚本顶部 `ACCESS_TOKEN`。
这里使用 OAuth bearer token，不能填写普通 Google API Key。显式 token 不自动刷新；
长任务建议安装 `google-auth` 后使用 ADC：不设置上述 token，并通过
`gcloud auth application-default login` 或 `GOOGLE_APPLICATION_CREDENTIALS` 配置凭据。
ADC 获取和刷新在线程中执行，不阻塞其他 HTTP 工作流；并发刷新使用共享锁。
可通过 `--quota-project` / `GOOGLE_CLOUD_QUOTA_PROJECT` 指定配额项目。

已有准确裁剪的 GCS 音频时，可以不配置上传 bucket：

```text
# gcs_urls.scp
utt001 gs://your-bucket/audio/utt001.wav
utt002 gs://your-bucket/audio/utt002.wav
```

```bash
python /path/to/infer_google_stt_v2.py \
  --wav-scp /path/to/wav.scp --url-scp /path/to/gcs_urls.scp \
  --project your-project-id --location us \
  --output /path/to/google/hyp.stm --raw
```

`--recognizer` 默认 `_`（隐式 recognizer），也接受完整资源名，其地域必须匹配 `--location`。
上传前缀默认为 `google-stt-v2/<运行UUID>/`，可用 `--gcs-prefix` 修改。
为输出真实词时间戳，`chirp_3` 每条音频限制为 20 分钟；其他模型的脚本时长上限为 8 小时，
实际还受所选模型的支持范围约束。不会自动切块或伪造时间对齐。

参考：[V2 文档](https://docs.cloud.google.com/speech-to-text/docs)、
[批量识别](https://docs.cloud.google.com/speech-to-text/docs/batch-recognize)、
[Chirp 3 的功能、地域和时长限制](https://docs.cloud.google.com/speech-to-text/docs/models/chirp-3)、
[BatchRecognize REST](https://docs.cloud.google.com/speech-to-text/docs/reference/rest/v2/projects.locations.recognizers/batchRecognize)。

## Azure Batch Transcription

使用 REST API `2025-10-15`，默认 `--locale zh-CN`，不指定模型时使用该语言的默认模型。
该版本的说话人配置为 `properties.diarization.enabled/maxSpeakers`，默认最大 35 人；
可通过 `--speaker-count` 设置 2–35 人的上限。脚本支持单声道，处理声道为 0，最长 240 分钟。

```bash
export AZURE_SPEECH_KEY='your-speech-resource-key'
export AZURE_SPEECH_ENDPOINT='https://your-resource.cognitiveservices.azure.com'
# 本地音频上传需要已有 Blob container 的 SAS URL，具备读取、创建、写入权限。
export AZURE_STORAGE_CONTAINER_URL='https://yourstorage.blob.core.windows.net/audio?<container-SAS>'

python /path/to/infer_azure_batch_transcription.py \
  --cuts /path/to/cuts.jsonl.gz --locale zh-CN \
  --output /path/to/azure/cuts_hyp.jsonl.gz --raw
```

Speech Key 优先级为 `--api-key` > `AZURE_SPEECH_KEY` > 脚本顶部 `API_KEY`。
也可用 `--endpoint` / `--base-url` 指定服务地址；未设置 endpoint 时使用
`AZURE_SPEECH_REGION` / `--region` 组成地域 endpoint。
`--model <Azure模型URI>` 可指定 base/custom model。

已有可供 Azure 下载的 URL 时，增加 `--url-scp /path/to/audio_urls.scp`，不需要上传 container。
私有 Blob URL 需要可读 SAS，URL 有效期应覆盖任务排队和处理时间。
本地上传前缀默认为 `azure-batch-transcription/<运行UUID>/`，可用 `--blob-prefix` 修改。
提交请求仅包含一个 cut；成功后遍历 files 分页，下载唯一的 `Transcription` 文件，跳过 report。
Speech Key 仅发送到配置的 Speech endpoint，下载结果和上传 Blob 时不附带此 Key。

`--time-to-live-hours` 默认 48，允许 6–744 小时，控制 Azure 任务及其托管结果的保留时间。
它不删除自行上传的源音频 Blob。

参考：[创建批量转写](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/batch-transcription-create?pivots=rest-api)、
[2025-10-15 Submit 参数](https://learn.microsoft.com/en-us/rest/api/speechtotext/transcriptions/submit?view=rest-speechtotext-2025-10-15)、
[获取批量结果](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/batch-transcription-get)。

## ElevenLabs Scribe V2

使用 curl 发起转写请求。通过环境变量 `ELEVENLABS_BASE_URL` 设置服务基址，也可用 `--base-url` 指定。
默认模型 `scribe_v2`，发送 multipart 字段 `file`、`model_id` 和 `diarize=true`。
`--no-diarization` 发送 `diarize=false`。不再自动发送 `webhook`、
`timestamps_granularity`、`tag_audio_events` 等官方接口参数。
默认另外发送 `additional_formats`，请求 `segmented_json`，开启 `include_speakers`
和 `include_timestamps`，将 `--segment-gap` 传为服务端的
`segment_on_silence_longer_than_s`（默认 1 秒）。
官方 `timestamps_granularity` 仅支持 `none`、`word`、`character`，不支持 `segment`；
服务端分段通过额外导出格式获取，响应仍可能包含 `words`。
参考：[接口文档](https://elevenlabs.io/docs/api-reference/speech-to-text/convert)、
[官方导出选项定义](https://github.com/elevenlabs/elevenlabs-python/blob/main/src/elevenlabs/types/export_options.py)。

```bash
export ELEVENLABS_API_KEY='your-api-key'
export ELEVENLABS_BASE_URL='https://your-elevenlabs-endpoint.example/v1'

python elevenlab-scribe-v2/infer_elevenlabs_scribe_v2.py \
  --cuts /path/to/cuts.jsonl.gz \
  --output /path/to/elevenlabs/cuts_hyp.jsonl.gz \
  --concurrency 8 --upload-concurrency 8 --raw
```

依赖 Linux 和 PATH 中的 `curl`。脚本裁剪音频并编码为 WAV，优先写入匿名内存文件，
通过继承的 `/proc/self/fd/<fd>` 地址供 curl 读取。若 Python 缺少 `memfd_create`、
容器阻止该调用或没有 `/proc/self/fd`，自动使用 `/dev/shm` 中的私有临时文件，
完成、失败或取消后删除；不会回退到磁盘 `/tmp`。
容器需提供可写的 `/dev/shm`（tmpfs）。若空间不足，可增大容器 `--shm-size`，
或降低 `--upload-concurrency`。无需为使用 memfd 而开启特权容器。
通过 `asyncio.create_subprocess_exec` 并发启动 curl，不经过 shell。
认证头也通过内存文件传递，不将 API Key 写入命令行参数。
Key 优先级为 `--api-key` > `ELEVENLABS_API_KEY` > 脚本顶部 `API_KEY`。

读取 curl stdout 的 JSON 响应，HTTP 状态码通过独立尾行分离；stderr 用于报告 curl 错误。
默认 `--segment-source api`：解析 `additional_formats` 中 `requested_format=segmented_json`
的 `content`（兼容 base64 编码），读取 JSON 的 `segments` 数组或顶层数组。
保留 API 的分段和 `text`，不再本地合并。实际导出段为 `{text, words}` 时，
从段内词取最小 `start`、最大 `end` 和唯一的非空 `speaker_id`，包含音频事件的时间；
也兼容段顶层提供 `start`、`end`、`speaker_id` 的结构。缺失说话人时使用 `S00`，
段内存在多个说话人且无段级标签时报错。零时长段保留，不丢弃文字。
服务需支持该导出格式并返回时间戳。解析失败时会报错。
可显式使用 `--segment-source words` 恢复旧的本地词合并行为。
words 模式保留 `start == end` 的零时长词及其文本，并按正常规则参与合并；
若无法并入相邻段，则原样输出零时长段，不估算或延长时间戳。
`cuts_hyp.jsonl.gz`、STM、raw 格式不变。

`--upload-concurrency` 默认 2，内存文件和上传名额保留至 curl 请求结束；
实际本地请求并发为它与 `--concurrency` 的较小值。要同时运行 8 条本地请求，两者均设为 8。
超时或取消会终止并回收 curl 子进程，关闭内存文件。POST 不自动重试。
`--request-timeout` 和 `--task-timeout` 默认 7200 秒，后者包含排队、音频处理及提交限速等待。
`--poll-qps`、`--poll-interval`、`--get-retries` 不参与单次 curl POST。
本地检查使用配置的大小和时长上限，服务限额由所用端点决定。

指定 `--language-code`、`--speaker-count` 或 `--keyterms` 时发送对应字段。`--url-scp` 通过 `source_url` 发送 HTTPS 地址。扩展字段的支持情况取决于服务端。
`--delete-remote` 启用转写后的 HTTP DELETE 清理，默认关闭。清理失败时会记录日志并继续返回转写。

## 统一输入输出与并发

- `--cuts` 接受 Lhotse `cuts.jsonl[.gz]`；`--wav-scp` 接受本地音频路径，
  相对路径以 scp 所在目录为基准，不执行 Kaldi 管道。
- 本地上传均加载准确的 cut 范围和指定声道，转为单声道 PCM16 WAV，保留采样率。
  多声道 cut 默认选首个已选声道，`--mono-mode mixdown` 可混音；Kaldi 输入选择录音首声道。
  `--audio-root` 可补全 Lhotse 相对路径。仅支持带 recording 的 MonoCut/MultiCut。
- `--url-scp` 每行 `<cut-id/utt-id> <URI>`；音频必须是准确的 cut 范围，以 cut 开始为零点，
  且为已选声道的单声道音频。不能把完整录音 URI 直接用于子 cut。
- `--output *.jsonl[.gz]` 输出 Lhotse，替换原监督，保留 recording、cut.start 等元数据。
  监督时间相对于 cut，不叠加 `cut.start`。其他后缀输出六列 STM：
  `cut-id 1 speaker start end text`。默认文件名与 Qwen/MOSS 一致。
- `--raw [path]` 写入 `{"cut_id":"...","transcripts":[转写对象]}`。
  `transcripts` 使用服务返回的结构，Google 为 file result，Azure 为转写结果文件，
  ElevenLabs 为 convert 返回对象。解析前保存；支持 JSONL 和 gzip JSONL。
- 始终写入 `logging.jsonl`，可用 `--logging` 修改；识别内容不重复写入服务日志，
  API Key、OAuth token 和认证头不记录。日志可能包含源音频和结果文件的 SAS URL。
- 数字说话人标签转为 `S01` 等，非数字标签保留原值（例如 `speaker_0`）；缺失时为 `S00`。
  Google 与 ElevenLabs 的 `--segment-source words` 模式将相邻同说话人词合为一段，超过 `--segment-gap` 秒的停顿切段，
  默认 1 秒；不同说话人以及重叠词保留为独立片段。Google 重复累计词按时间和词内容去重，
  后返回的标签覆盖先前标签。Azure 沿用 phrase 边界和 display 文本。
- 静音保存为空监督。存在文本却缺少词/片段时间戳时失败；非正时长片段跳过并记录 warning
  （ElevenLabs 两种模式均保留零时长；words 模式负时长词仍跳过，api 模式段内负时长词报错）；
  非有限、明显越界时间戳报错。失败 cut 清空原监督并标记 `failed`，STM 不输出该输入。
- `custom.google_stt_v2.status` / `custom.azure_batch_transcription.status` /
  `custom.elevenlabs_scribe_v2.status` 保存 `succeeded` / `failed`，供恢复区分静音和失败。

默认 `--concurrency 8`，在途和待写结果合计不超过该值，结果按输入顺序写出并 flush。
`--upload-concurrency 2` 限制同时持有的 WAV 缓冲区/上传；`--max-upload-mb 512` 限制每条 WAV
大小，可根据资源调整，但不能超过对应客户端的文件上限。
`--submit-rpm 60` / `--poll-qps 10` 是脚本限速默认值，不代表账户实际配额。
Google/Azure 的任务超时默认 7200 秒，单次请求默认 120 秒，轮询间隔默认 3 秒。
GET 网络错误、429、5xx 最多额外重试 3 次，参考数值型 `Retry-After`；POST/PUT 不自动重试。

默认遇错停止安排新输入，已启动任务继续保存；`--continue-on-error` 可继续。
只要出现失败，退出码为 1。`--resume` 跳过已经保存的成功输入（包括静音），先复用同一 cut
的有效 raw。Google/Azure 在没有可用 raw 时，按新到旧查询日志中去重后的历史 task ID，仍在运行的任务继续等待。
只有候选任务均明确失败/失效（包括 HTTP 404/410）后才重提一次，追加 raw 和日志；
网络错误、鉴权失败、429、5xx 不自动触发重提。`--overwrite` 重跑。恢复时使用同一平台、输入、
输出及识别参数。`--offset` / `--limit` 先选择输入范围，再执行恢复跳过。

上传至 GCS/Blob 的音频保留在本次运行的 UUID 前缀中，可按前缀清理或配置存储生命周期。
Google/Azure 超时后远端任务可能仍在运行；`--resume` 会继续查询日志中的 task ID，而不是新建识别请求。

## 字词时间戳为零时的文本保留

Google STT V2、Gemini 3.5 和 ElevenLabs 的字词合并路径均保留 `start == end` 的字词，包括句首、句尾、连续零时长字词和说话人切换处。它们参与 segment 文本拼接与边界计算；若整个 segment 都为零时长，STM/Lhotse 仍保留文本及原始零时长，不人为增加持续时间。Google 同一结果中时间戳、文本相同的重复字词也会保留，同时继续合并累计返回的说话人标签更新。

可重新运行转写以应用零时长处理规则。`--resume` 会跳过已保存的成功输入。
