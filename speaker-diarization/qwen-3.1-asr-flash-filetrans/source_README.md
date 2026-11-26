# Qwen filetrans API 测试

`infer_qwen_asr_filetrans.py` 的默认模型是官方名称
`qwen-audio-3.1-asr-flash-filetrans`，通过 `asyncio` 和 HTTPX 异步并发上传音频、
提交任务、轮询状态并下载转写 JSON。默认同时处理最多 8 个输入。
支持 Lhotse `cuts.jsonl/.jsonl.gz` 和 Kaldi `wav.scp`。

支持 **filetrans + 公网 URL / 百炼临时 OSS URL**。官方音频规格将 filetrans 的输入列为
公网文件 URL，HTTP 接口还支持百炼上传生成的临时 `oss://` URL；支持 base64 的
`qwen-audio-3.1-asr-flash` 是另一个同步模型。

- [非实时语音识别指南](https://docs.bailian.console.aliyun.com/zh/model-studio/non-realtime-speech-recognition-user-guide)
- [Filetrans HTTP 参数](https://docs.bailian.console.aliyun.com/zh/model-studio/fun-asr-recorded-speech-recognition-http-api)
- [各模型音频输入规格](https://docs.bailian.console.aliyun.com/zh/model-studio/asr-model)
- [同步 Flash 接口及 base64 输入](https://help.aliyun.com/zh/model-studio/fun-asr-flash-recorded-speech-recognition-http-api)
- [上传文件获取百炼临时 URL](https://help.aliyun.com/zh/model-studio/get-temporary-file-url/)
- [模型请求限额](https://help.aliyun.com/zh/model-studio/qwen-audio-3-1-asr-flash-filetrans)

## 环境与 API Key

使用 Python 3.11+。基本依赖为 `httpx`、`lhotse`；本地音频上传模式
还需要 `soundfile`、`numpy`，自有 OSS 上传另外需要 `oss2`。
其他环境可按需使用 `uv pip install --python <python路径>` 安装。

脚本顶部预留 `API_KEY = ""`，也可以配置环境变量：

```bash
export DASHSCOPE_API_KEY='填写百炼 API Key'
```

优先级为 `--api-key` > `DASHSCOPE_API_KEY` > 脚本中的 `API_KEY`。
默认使用北京地域仍受支持的 `https://dashscope.aliyuncs.com/api/v1`。
设置 `DASHSCOPE_WORKSPACE_ID` 或传入 `--workspace-id` 后使用文档推荐的业务空间域名。
新加坡地域使用 `--region ap-southeast-1`，需要对应地域的 API Key。
`--base-url` 可直接覆盖域名，接受服务根地址或以 `/api/v1` 结尾的地址。

## 并发与限速

`--concurrency 8` 指同时处理最多 8 条音频，包含等待上传及等待 ASR 完成的输入；
`--concurrency 1` 可恢复串行处理。上传和轮询使用异步 HTTP 请求，其他音频可以在某个任务等待时继续处理。
`--upload-concurrency 2` 限制同时编码/上传的本地 WAV 数量，控制内存占用。
音频解码和自有 OSS SDK 调用在线程中执行，避免阻塞 HTTP 请求所在的事件循环。

三个接口分别使用全进程共享的异步限速器，等待和重试不会阻塞其他任务：

| 接口 | 默认限额 | 参数 |
| --- | --- | --- |
| 获取临时上传凭证 | 100 QPS | `--bailian-upload-qps`，大于 0 且不超过 100 |
| 提交 ASR 任务 | 600 RPM，均匀发送约 10 次/秒 | `--submit-rpm`，大于 0 且不超过 600 |
| 查询所有任务状态 | 总计 20 QPS | `--poll-qps`，扩容后可设置至 100 |

官方模型文档列出的是提交 RPM，未单独公布这个模型的任务并发数量上限；
8 是脚本默认的客户端并发数，可按账号配额和本机资源调整。
查询接口默认 20 QPS，超过 20 的值只适用于已扩容的账号。
同账号、同模型的多个脚本进程还需分配各自速率，避免合计超过服务端限额。
解析后的 cuts/STM 按选中输入的顺序保存；输入窗口和等待写出的结果数量也受 `--concurrency` 限制。
`raw.jsonl` 与 `logging.jsonl` 按事件发生顺序写入，通过 `cut_id` 对应输入。

## 本地音频上传百炼免费临时存储

只需百炼 API Key，使用 `--bailian-upload`（别名 `--bailian-temp-upload`）选择此模式，
无需配置自有 OSS bucket 或 AccessKey，也无需安装 DashScope SDK。

```bash
export DASHSCOPE_API_KEY='填写百炼 API Key'

python qwen-3.1-asr-flash-filetrans/infer_qwen_asr_filetrans.py \
  --cuts /path/to/cuts.jsonl.gz \
  --bailian-upload \
  --concurrency 8 --upload-concurrency 2 \
  --output /path/to/output/cuts_hyp.jsonl.gz \
  --raw --limit 2

python qwen-3.1-asr-flash-filetrans/infer_qwen_asr_filetrans.py \
  --wav-scp /path/to/wav.scp \
  --bailian-upload --bailian-max-upload-mb 1024 \
  --output /path/to/output/hyp.stm \
  --raw /path/to/output/api_raw.jsonl.gz
```

每个输入按以下顺序处理：

1. 加载 cut 对应的时间范围和声道，导出为单声道 PCM16 WAV，保留采样率。
2. 用同一 API Key 请求 `GET <base-url>/uploads?action=getPolicy&model=<model>`，
   获取本次模型的临时上传凭证。先完成 WAV 编码再请求凭证，减少凭证过期的可能。
3. 向返回的 `data.upload_host` 发送 multipart 表单，携带临时 OSS 凭证和 WAV 文件。
   `file` 是最后一个表单域。此请求不携带百炼 API Key。
4. 使用 `data.upload_dir/<唯一文件名>` 生成 `oss://...` 临时地址，将 `upload_url` 事件保存到服务日志。
5. 将地址放入 filetrans 的 `input.file_urls`，提交时自动设置
   `X-DashScope-Async: enable` 和 `X-DashScope-OssResourceResolve: enable`，
   然后轮询任务、下载转写 JSON、保存解析结果。

上传和推理使用同一模型、同一 API Key，并复用 `--base-url` / `--workspace-id` / `--region`
选择的服务地址。临时文件有效期为 **48 小时**。单文件最大 **1 GiB**；如果上传凭证的
`max_file_size_mb` 更小，按该值限制。脚本还根据 `capacity_limit_mb` 对本次运行累计尝试上传量
做保守检查。单次运行可进一步用 `--bailian-max-upload-mb` 设置累计 WAV 大小上限（单位 MiB），
超过上限会停止该输入的上传；默认 0 表示不设置用户自定义上限。
上传 POST 超时或返回错误时，已尝试发送的文件仍计入预算，避免服务端已经保存文件却未收到响应时少计。

获取上传凭证的 `/uploads` 接口按“阿里云主账号 + 模型”共享 **100 QPS** 上限。
脚本默认对该接口限制为 100 QPS，使用单调时钟按间隔发送请求，GET 重试同样计入限速，
空闲后也不会集中补发请求。`--bailian-upload-qps 50` 可主动降低速率，取值必须大于 0 且不超过 100。
此限速覆盖当前脚本进程；同账号、同模型运行多个进程或其他程序时，应分配各进程的速率，
使合计不超过 100 QPS。音频上传 POST、ASR 提交和任务轮询不占用这项上传凭证 QPS。

此 `getPolicy → OSS 表单上传` 流程没有文档化的手动删除入口，也不返回 `file_id`，
文件依赖服务端 48 小时后自动清理。`Files.delete(file_id)` 属于另一套文件管理接口，
不能直接把临时 OSS 路径当作 `file_id` 删除。上传凭证中的每日容量限制也不能视为
删除文件后立即恢复的剩余额度；本次运行的检查无法获知其他运行已经消耗的额度。
需要每次成功处理后主动释放存储时，使用下面的自有 OSS 模式和 `--cleanup-uploaded-audio`。

## 已有公网音频 URL

准备 `audio_urls.scp`，每行使用输入 cut ID / utterance ID 对应一个 URL：

```text
utt-001 https://example.com/audio/utt-001.wav
utt-002 https://example.com/audio/utt-002.wav?your-signed-query
```

也可在映射文件中提供同账号、同模型且尚未过期的百炼临时地址，例如
`utt-001 oss://dashscope-instant/account/path/utt-001.wav`，调用时自动添加临时资源解析头。

URL 指向的音频必须与 cut 的时间范围一致，以 cut 开始为音频零时刻，并将待识别声道放在
声道 0。默认开启说话人分离，URL 音频应为单声道。不能直接用整段录音 URL 代替其子 cut。
脚本会检查返回的原始音频时长和句子时间戳，发现明显不匹配时报告错误。
本地 `wav.scp` 路径相对于 `wav.scp` 所在目录解析，不支持 Kaldi 管道命令。
Lhotse 录音路径按 manifest 保存的路径读取，可通过 `--audio-root` 指定相对路径前缀。

```bash
python qwen-3.1-asr-flash-filetrans/infer_qwen_asr_filetrans.py \
  --cuts /path/to/cuts.jsonl.gz \
  --url-scp /path/to/audio_urls.scp \
  --output /path/to/output/cuts_hyp.jsonl.gz \
  --raw --limit 2

python qwen-3.1-asr-flash-filetrans/infer_qwen_asr_filetrans.py \
  --wav-scp /path/to/wav.scp \
  --url-scp /path/to/audio_urls.scp \
  --output /path/to/output/hyp.stm \
  --raw /path/to/output/api_raw.jsonl.gz
```

## 本地音频自动上传 OSS

设置以下 OSS 环境变量。
OSS 使用公网 endpoint；桶可以保持私有，脚本生成带有效期的 GET 签名 URL。
临时访问凭证可另外设置 `OSS_SECURITY_TOKEN`。

```bash
export OSS_ACCESS_KEY_ID='填写 OSS AccessKey ID'
export OSS_ACCESS_KEY_SECRET='填写 OSS AccessKey Secret'
export OSS_ENDPOINT='https://oss-cn-beijing.aliyuncs.com'
export OSS_BUCKET_NAME='填写 bucket 名称'

python qwen-3.1-asr-flash-filetrans/infer_qwen_asr_filetrans.py \
  --cuts /path/to/cuts.jsonl.gz \
  --oss-upload \
  --output /path/to/output/cuts_hyp.jsonl.gz \
  --raw --language-hints zh en --limit 2
```

`--cuts` 也可替换为 `--wav-scp /path/to/wav.scp`。每个 cut 单独加载、裁剪并导出为
PCM16 WAV，保留采样率。Lhotse 使用 cut 指定的声道；多声道 cut 默认取其中首个声道，
`--mono-mode mixdown` 可对已选声道混音。Kaldi 输入沿用参考脚本，选择录音首个声道。
每次运行使用独立 OSS 前缀，默认为 `qwen-asr-filetrans/<运行UUID>/`。
上传对象保留在该前缀中，可在任务结束后按目录清理；签名 URL 默认有效一天。
`--oss-prefix`、`--oss-url-expiry` 可修改这两个值。URL 有效期必须超过任务超时加请求超时。

添加 `--cleanup-uploaded-audio` 后，每个输入成功完成推理、保存结果并 flush 后，
删除该输入由本次运行上传的 OSS 对象。仅清理当前 uploader 创建的对象；
对已有 URL 映射和百炼免费临时上传，此选项会直接报告不支持。
推理失败、超时、中断时保留对象，确保可能仍在执行的异步任务可以读取音频。
删除失败会记录 `cleanup_error` 并返回非零，已经保存的识别结果仍然保留。

## 输出与失败处理

输出格式由文件后缀决定。

- `--output *.jsonl` / `*.jsonl.gz`：保存 Lhotse cuts，用 API 句子替换原有 supervisions，
  保留 cut ID、start、duration、recording 和其他 cut 元数据。supervision 时间相对于 cut，
  **不叠加原录音中的 cut.start**。Kaldi 输入同样可以生成 Lhotse cuts。
  `custom.qwen_asr_filetrans.status` 记录 `succeeded` / `failed`，用于恢复时区分静音成功与失败。
- 其他输出后缀：保存六列 STM：`cut-id 1 speaker start end text`，与参考脚本一致。
- 不指定 `--output`：Lhotse 默认保存到输入目录的 `cuts_hyp.jsonl.gz`；Kaldi 默认保存为
  `wav.scp` 同目录的 `wav.stm`。
- `--raw`：输出目录中的 `raw.jsonl`；`--raw <path>` 可指定 JSONL 或 gzip JSONL 文件。
  每次取得转写响应后写入一行 `{"cut_id": "...", "transcripts": [...]}`。静音响应也会写入。
  `transcripts` 保存服务返回的文本、时间戳和说话人信息，可用于恢复解析。
- `logging.jsonl`：始终在输出目录生成，`--logging <path>` 可指定 JSONL 或 gzip JSONL 文件。
  服务事件包含 UTC `timestamp`、`cut_id`、输入信息、HTTP 状态和请求/响应。
  `stage` 包含 `run_start`、`upload_policy`、`upload`、`upload_url`、`request`、`submit`、
  `poll`、`transcription`、`result_saved`、`resume_skip`、`cleanup`、错误/中断事件和 `run_end`。
  下载结果中的 `file_url`、音频 `properties` 等服务元数据保存于此，不重复保存 `transcripts`。
  上传凭证中的 `policy`、`signature`、`oss_access_key_id` 脱敏为 `<redacted>`。
  日志不保存百炼 API Key 或认证头，但可能包含音频与结果的签名 URL。
  每条结果/事件立即写入并 flush，超时或中断后可以从日志中的提交响应取得 task ID。

句子时间戳从毫秒转为秒，整数 `speaker_id` 映射为 `S00`、`S01` 等，无说话人字段时使用
`S00`。静音的空转写保留为空 supervisions；有文本但没有句子时间戳时报告解析错误。
单句 `end_time <= begin_time`（零时长或时间倒序）时跳过该句，保留同一音频中的其他有效句子，
正常保存结果。控制台和 `logging.jsonl` 会记录带句子索引/时间戳的 warning。

默认开启说话人分离，可用 `--no-diarization` 关闭；`--speaker-count 2` 提供人数提示，
`--keep-dialect` 保留方言表达。`--offset` / `--limit` 可选择少量输入测试。
默认轮询间隔为 3 秒，任务超时为 7200 秒，单次 HTTP 请求超时为 120 秒，均可配置。
GET 的网络异常、429 和 5xx 默认最多重试 3 次；POST 提交失败直接报告，避免重复创建计费任务。

默认遇到首个输入失败后停止接收新输入，**已启动的并发任务继续完成并保存结果**，返回非零退出码。
`--continue-on-error` 可继续处理后续输入，
结束时仍返回非零；失败的 Lhotse cut 保存为空 supervisions，STM 不产生该输入的行。
转写与响应记录随处理进度写入文件。输出文件已存在时使用 `--resume` 继续，或 `--overwrite` 重跑。
支持带 recording 的 MonoCut/MultiCut；MixedCut 需要先物化为独立录音。

## 断点恢复

在原命令上增加 `--resume`，使用同一批输入、同一输出路径及识别参数即可续跑。
`--resume` 与 `--overwrite` 互斥；没有历史输出时也可以使用 `--resume` 开始运行。

```bash
python qwen-3.1-asr-flash-filetrans/infer_qwen_asr_filetrans.py \
  --cuts /path/to/cuts.jsonl.gz \
  --bailian-upload --concurrency 8 \
  --output /path/to/output/cuts_hyp.jsonl.gz \
  --raw --resume
```

- 按 cut ID / utterance ID 跳过**已保存的成功结果**，不再上传音频或调用 ASR。
  例如上次 4 条输入中 2 条失败，本次只处理失败的 2 条。
- 未保存的输入先按 cut ID 查找 raw，从后往前复用可解析的已有结果，不重复追加 raw。
  无可用 raw 时，按新到旧查询日志中的不同 task ID，重复 ID 只检查一次；仍在运行的任务继续等待。
  所有候选任务均明确失败/失效（包括 UNKNOWN、HTTP 404/410）后才重新上传并提交，每次运行每条音频最多新建一个任务。
  网络错误、鉴权失败、限流和 HTTP 5xx 不自动触发重提。
- `raw.jsonl` 和 `logging.jsonl` 直接追加，支持 `.jsonl.gz` 的 gzip 追加，保留此前内容。
  同一 cut 多次返回转写时，raw 保留每次识别结果；通过日志查看每次尝试与错误。
- Lhotse 输出先以原子替换移除历史失败占位，再追加新结果，避免重复 cut ID；原有成功记录完整保留。
  STM 保留原有成功行并追加新结果；新版日志还用于检查句子行数，未保存完整的输入会移除旧行后重试。
  恢复后的顺序为原有成功结果在前，本次处理结果按本次输入顺序追加。
- 静音成功也会跳过：Lhotse 使用结果中的状态字段；STM 没有静音行，依靠同一 `--logging` 文件中的
  `result_saved` 事件。该事件在结果 flush 后记录，音频清理失败不要求重新识别。
- 兼容旧版输出：非空 Lhotse/STM 结果可跳过；旧版空 Lhotse cut 结合服务日志判断是否成功。
  缺少状态与日志时，空 cut 会保守重试；旧版没有保存事件的静音 STM 输入也会重试。
- `--offset` / `--limit` 先选择原输入范围，再在该范围内跳过成功项。
  全部已成功时不调用 API，正常返回 0；日志中的 `run_end.skipped` 记录跳过数量。

恢复时保留原来的 `--raw` / `--logging` 路径，尤其是 STM 输出需要保留服务日志以识别静音成功。
如果删除了 output，脚本会优先用有效 raw 或已有任务结果重建输出。
JSONL/STM 内容损坏或 gzip 截断需先修复；脚本不会自动丢弃损坏记录。

## DeepSeek 筛查转写中的个人敏感信息

`filter_sensitive_jsonl.py` 读取含 `source_id`、`raw_output` 的 JSONL / JSONL.gz，
通过 `--base-url` 配置筛查服务地址，默认模型为 `deepseek-v4.1-flash`。只发送 `raw_output`，不将 `source_id` 等元数据交给模型，
因此 ID 中的手机号不参与判定。依赖 `httpx` 和 Python 3.11+。

关闭思考（默认），每条生成预算为 512 tokens：

```bash
python /path/to/filter_sensitive_jsonl.py \
  --input /path/to/raw.jsonl \
  --output /path/to/sensitive.jsonl \
  --source-ids-output /path/to/filter_source_ids.txt \
  --thinking off --max-tokens 512 --concurrency 8
```

开启思考，强度固定为 `low`，每条生成预算为 2048 tokens：

```bash
python /path/to/filter_sensitive_jsonl.py \
  --input /path/to/raw.jsonl \
  --output /path/to/sensitive_thinking.jsonl \
  --source-ids-output /path/to/filter_source_ids_thinking.txt \
  --thinking on --max-tokens 2048 --concurrency 8
```

- `--output` 保存命中的输入记录，保留 `source_id`、`raw_output`、分块元数据等所有原字段，
  增加 `pii` 字段，包含 `contains_pii`、`pii_types` 和最多三个原文证据片段。例如：
  `{"source_id":"example","raw_output":"我的手机号是13800138000。","pii":{"contains_pii":true,"pii_types":["phone_number"],"evidence":["13800138000"]}}`。
- `--source-ids-output` 可选，输出去重后的待过滤 ID，每行一个。同一个 `source_id` 的任一
  chunk 命中，该 ID 就进入列表；下游可按该列表删除对应源的全部 chunk。主 JSONL 只记录命中的 chunk。
- 检查手机号、详细家庭/收货/装机地址、证件号码、银行卡号、个人邮箱/账号、完整真实姓名、
  密码/验证码及其他个人隐私；提示词包含中文口述数字、时间戳及说话人标记的处理规则。
  普通套餐价格、流量、合约时长和“家里有 wifi”等表述不应命中。
- `--max-tokens` 默认 1024，限制每条请求的**生成总量，包括思考和最终回答**，不限制输入 token。
  每个有效输入行只请求一次，不自动重试。达到预算时将该行记为错误，不把截断结果判为干净。
- 异步请求并发默认 8，`--concurrency` 只接受 1–8。在途任务和待写结果数量也不超过该值，
  不一次性加载整个文件；命中结果按输入顺序立即写入并 flush。
- 超时、HTTP 错误、非法输入、无效模型结果或证据不在原文中，都写入
  `<output>.errors.jsonl`（可用 `--errors-output` 覆盖），继续处理后续行，最后返回退出码 1。
  错误文件保留有效 JSON 输入的 `source_id`、`chunk_index`、`raw_output`，可单独复查或重跑。
  失败行不进入命中 ID 列表，不能视为已通过筛查。
- `--timeout` 限制单条总耗时，默认 120 秒；`--limit N` 可先检查前 N 个非空行。
  每行独立判断，不跨 chunk 拼接；分散在不同 chunk 中的信息需要额外合并后检查。
- `--base-url` 接受服务根地址或 `/v1` 地址；`--model` 可替换为服务实际注册的模型名。
  有认证时使用 `--api-key` 或 `DEEPSEEK_API_KEY`。已有输出默认拒绝覆盖，重跑需加 `--overwrite`。

本地请求使用 `chat_template_kwargs` 设置一致的 `thinking` / `enable_thinking` /
`thinking_mode` 开关；开启时在请求和模板参数中都设置 `reasoning_effort="low"`。
参数依据：[SGLang DeepSeek 调用文档](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx)、
[DeepSeek-V4.1-Flash 官方模板](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/chat_template.jinja)。

## 按 source_id 过滤并匿名化 wav.scp / RTTM

`filter_anonymize_kaldi.py` 接续上一步的筛查结果，从 Kaldi `wav.scp` 和 RTTM
中删除名单里的记录，再将**保留记录**的完整 `数字_数字` ID 做 HMAC-SHA256 单向散列。
仅使用 Python 标准库，无须安装依赖。

```bash
python /path/to/filter_anonymize_kaldi.py \
  --filter-source-ids /path/to/filter_source_ids.txt \
  --wav-scp /path/to/wav.scp \
  --rttm /path/to/input.rttm \
  --output-dir /path/to/filtered
```

输出为 `/path/to/filtered/wav.scp_filer` 和 `/path/to/filtered/rttm_filter`，
文件名沿用需求中的拼写。省略 `--output-dir` 时写入输入 `wav.scp` 所在目录；
也可通过 `--wav-scp-output`、`--rttm-output` 分别指定文件名。

- 名单支持每行一个完整 `source_id` 的文本，也支持上一脚本生成的含 `source_id` 的命中 JSONL。
  接受空行、`#` 注释行、UTF-8 BOM，重复 ID 自动去重。完整 ID 精确匹配，
  第一部分相同但第二部分不同的记录分别处理。ID 必须符合 `数字_数字`，两部分均至少一位，
  长度不限，保留前导零，例如 `7_102`、`0012345678901234567890_103`。
- 替换 `wav.scp` 第一列和 RTTM 第二列，两个文件使用同一匿名 ID。
  格式为 `src_` 加 64 位十六进制摘要，两部分数字一起散列，不保留原 ID 的任何字段。
  不输出原 ID 与匿名 ID 的映射表。
- 用随机生成的 32 字节密钥进行 HMAC-SHA256；默认密钥文件是**输入** `wav.scp`
  同目录的 `.source_id_hmac.key`，首次自动生成，权限为 `0600`，后续自动复用。
  `--key-file /path/to/source_id.key` 可另行指定；密钥文件格式为恰好 32 字节的二进制文件。
  相同密钥和原 ID 得到相同匿名 ID，不同密钥得到不同匿名 ID。密钥需要保密，
  后续处理其他批次时复用同一文件可保持 ID 一致；`--overwrite` 不会重置密钥。
- `wav.scp` 中的音频路径、含空格的路径和管道命令保留，不执行管道、不移动或重命名音频。
  **本脚本只处理记录 ID，路径中已有的原 ID、RTTM 说话人字段不会被改写。**
  输出 `wav.scp_filer` 按匿名 ID 重新排序；RTTM 保留原行顺序、说话人和时间字段。
- RTTM 支持 9/10 列的 `SPEAKER` 行。同一 ID 的所有 RTTM 行都会同步删除或替换。
  过滤名单后只保留两个文件 ID 的交集：RTTM 中找不到对应 wav 的 ID 会整组删除，
  每个 ID 输出一次 `WARNING`；wav 中找不到对应 RTTM 的 ID 也会删除，并输出数量警告。
  这种 ID 不匹配不再中断处理，正常生成输出并返回成功；两个输出包含完全相同的 ID 集合。
  `rttm_ids_without_wav`、`wav_ids_without_rttm` 统计因不匹配而删除的 ID 数量，
  `wav_removed` / `rttm_removed` 包含名单过滤和不匹配清理的全部删除行数。
  输入格式异常、重复 wav ID、非法时间戳也会报错，校验完成前不发布输出文件。
- 默认拒绝覆盖已有输出，重跑用 `--overwrite`。输入、输出、密钥文件之间禁止路径重合。
  控制台输出文件路径、处理数量和未匹配的过滤 ID 数量。

实现参考：[Python HMAC](https://docs.python.org/3.12/library/hmac.html)、
[Python secrets](https://docs.python.org/3.12/library/secrets.html)、
[Kaldi wav.scp 格式](https://kaldi-asr.org/doc/data_prep.html)、
[dscore RTTM 格式](https://github.com/nryant/dscore#rttm)。

## 从 Lhotse cuts_hyp 导出 RTTM

`export_cuts_to_rttm.py` 直接读取 Lhotse `cuts_hyp.jsonl` / `cuts_hyp.jsonl.gz`
中的 `supervisions`，导出标准 10 列 `SPEAKER` RTTM。脚本仅依赖 Python 标准库，
逐行读取 manifest，不加载音频。

```bash
python /path/to/export_cuts_to_rttm.py \
  --input /path/to/cuts_hyp.jsonl.gz \
  --output /path/to/hyp.rttm
```

- 默认 `--id-field cut`：RTTM 第二列使用 `cut.id`，起点使用 cut 内的相对时间，
  适用于以 cut ID 为键的 `wav.scp`，与本目录 filetrans 脚本的 STM ID/时间约定一致。
  不会默认将 `recording_id` 当作 `cut.id`，也不会额外叠加 `cut.start`。
- 导出原录音时间轴时，增加 `--id-field recording`：使用录音 ID，
  RTTM 起点为 `cut.start + supervision.start`。录音 ID 优先取 `recording.id`，
  缺失时使用 features 或监督中的 `recording_id`。
  例如 cut 从第 100 秒开始，监督相对起点为 3 秒：默认输出第 3 秒，录音模式输出第 103 秒。
- 默认声道为 `1`，可用 `--channel 2` 等指定固定声道。
  `--channel original` 使用监督中的 Lhotse 声道编号加一，多声道监督对每个声道各输出一行。
- 说话人沿用 `supervision.speaker`，名称中的空白替换为下划线；缺失或为空时默认 `S00`，
  可用 `--default-speaker unknown` 调整。保留不同说话人的重叠片段，
  不合并片段、不重新编号或跨 chunk 对齐说话人。
- 时间保留六位小数。超出 cut 边界的监督裁剪到 cut 范围并输出 `WARNING`；
  时长非正、NaN/Inf、无交集、缺少必要字段等无效监督输出 `WARNING` 并跳过。
  无有效监督的 cut 不产生 RTTM 行，计入 `empty_cuts`。
- 支持 `MonoCut` / `MultiCut`；`MixedCut` 需要先物化。非法 JSON、错误 cut 元数据、
  重复 cut ID 等会报错，保留已有输出。默认拒绝覆盖，重跑使用 `--overwrite`。
  省略 `--output` 时，默认保存为输入文件同目录的 `cuts_hyp.rttm`。

时间约定与格式参考：[Lhotse Cut 时间说明](https://lhotse.readthedocs.io/en/v1.8/_modules/lhotse/cut/base.html)、
[RTTM 格式](https://github.com/nryant/dscore#rttm)。
